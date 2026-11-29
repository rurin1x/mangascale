//! Optional cuFFT-backed ONNX operator for the GFISR checkpoint.
//!
//! The stock ONNX export represents every inverse FFT as a dense 896x896
//! MatMul because ONNX Runtime has no CUDA DFT kernel. That conversion is
//! correct but much slower than PyTorch's cuFFT path. This module registers a
//! custom `FFT` operator for a rewritten model and uses the cuFFT/cuBLAS DLLs
//! already present in the CUDA runtime package. CPU builds and models without
//! the custom domain keep using the regular ONNX session.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;
use ort::AsPointer;
use ort::operator::{
    ComputeContext, Kernel, KernelContext, Operator, OperatorDomain, OperatorInput, OperatorOutput,
};
use ort::value::{DynTensorValueType, TensorElementType};

pub const DOMAIN: &str = "ai.mangascale";
const C2C: i32 = 0x29;
const R2C: i32 = 0x2a;
const FORWARD: i32 = -1;
const INVERSE: i32 = 1;

type PlanMany = unsafe extern "system" fn(
    *mut usize,
    i32,
    *mut i32,
    *mut i32,
    i32,
    i32,
    *mut i32,
    i32,
    i32,
    i32,
    i32,
) -> i32;
type ExecC2c = unsafe extern "system" fn(usize, *mut c_void, *mut c_void, i32) -> i32;
type ExecR2c = unsafe extern "system" fn(usize, *mut c_void, *mut c_void) -> i32;
type SetStream = unsafe extern "system" fn(usize, *mut c_void) -> i32;
type DestroyPlan = unsafe extern "system" fn(usize) -> i32;
type CreateBlas = unsafe extern "system" fn(*mut usize) -> i32;
type DestroyBlas = unsafe extern "system" fn(usize) -> i32;
type SetBlasStream = unsafe extern "system" fn(usize, *mut c_void) -> i32;
type Scale = unsafe extern "system" fn(usize, i32, *const f32, *mut f32, i32) -> i32;
struct Cufft {
    _library: Library,
    plan_many: PlanMany,
    exec_c2c: ExecC2c,
    exec_r2c: ExecR2c,
    set_stream: SetStream,
    destroy: DestroyPlan,
}

struct Cublas {
    _library: Library,
    create: CreateBlas,
    destroy: DestroyBlas,
    set_stream: SetBlasStream,
    scale: Scale,
}

struct Libs {
    cufft: Cufft,
    cublas: Cublas,
}

static LIBS: OnceLock<Result<Arc<Libs>, String>> = OnceLock::new();

fn load_library(candidates: &[&str]) -> Result<Library, String> {
    let mut errors = Vec::new();
    for name in candidates {
        match unsafe { Library::new(name) } {
            Ok(library) => return Ok(library),
            Err(error) => errors.push(format!("{name}: {error}")),
        }
    }
    Err(errors.join("; "))
}

fn libs() -> Result<Arc<Libs>, String> {
    LIBS.get_or_init(|| {
        let cufft_library = load_library(&["cufft64_11.dll", "cufft64_12.dll", "cufft64_10.dll"])?;
        let cublas_library = load_library(&["cublas64_12.dll", "cublas64_11.dll"])?;
        unsafe {
            let plan_many = *cufft_library
                .get::<PlanMany>(b"cufftPlanMany\0")
                .map_err(|error| format!("cufftPlanMany: {error}"))?;
            let exec_c2c = *cufft_library
                .get::<ExecC2c>(b"cufftExecC2C\0")
                .map_err(|error| format!("cufftExecC2C: {error}"))?;
            let exec_r2c = *cufft_library
                .get::<ExecR2c>(b"cufftExecR2C\0")
                .map_err(|error| format!("cufftExecR2C: {error}"))?;
            let set_stream = *cufft_library
                .get::<SetStream>(b"cufftSetStream\0")
                .map_err(|error| format!("cufftSetStream: {error}"))?;
            let destroy = *cufft_library
                .get::<DestroyPlan>(b"cufftDestroy\0")
                .map_err(|error| format!("cufftDestroy: {error}"))?;
            let create = *cublas_library
                .get::<CreateBlas>(b"cublasCreate_v2\0")
                .map_err(|error| format!("cublasCreate_v2: {error}"))?;
            let blas_destroy = *cublas_library
                .get::<DestroyBlas>(b"cublasDestroy_v2\0")
                .map_err(|error| format!("cublasDestroy_v2: {error}"))?;
            let blas_stream = *cublas_library
                .get::<SetBlasStream>(b"cublasSetStream_v2\0")
                .map_err(|error| format!("cublasSetStream: {error}"))?;
            let scale = *cublas_library
                .get::<Scale>(b"cublasSscal_v2\0")
                .map_err(|error| format!("cublasSscal: {error}"))?;
            Ok(Arc::new(Libs {
                cufft: Cufft {
                    _library: cufft_library,
                    plan_many,
                    exec_c2c,
                    exec_r2c,
                    set_stream,
                    destroy,
                },
                cublas: Cublas {
                    _library: cublas_library,
                    create,
                    destroy: blas_destroy,
                    set_stream: blas_stream,
                    scale,
                },
            }))
        }
    })
    .clone()
}

fn axis2_plan(width: i32) -> (i32, i32, i32) {
    // One channel is W independent height transforms; the channel plane is
    // handled by advancing the pointer by H*W complex values.
    (width, width, 1)
}

fn axis2_channel_complex(height: i32, width: i32) -> usize {
    (height as usize) * (width as usize)
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct PlanKey {
    n: i32,
    istride: i32,
    idist: i32,
    ostride: i32,
    odist: i32,
    batch: i32,
    kind: i32,
}

struct State {
    libs: Arc<Libs>,
    plans: HashMap<PlanKey, usize>,
    blas: usize,
}

impl State {
    fn new(libs: Arc<Libs>) -> Self {
        Self {
            libs,
            plans: HashMap::new(),
            blas: 0,
        }
    }

    fn plan(&mut self, key: PlanKey) -> Result<usize, String> {
        if let Some(plan) = self.plans.get(&key) {
            return Ok(*plan);
        }
        let mut handle = 0usize;
        let mut n = key.n;
        let mut out_n = if key.kind == R2C {
            key.n / 2 + 1
        } else {
            key.n
        };
        let result = unsafe {
            (self.libs.cufft.plan_many)(
                &mut handle,
                1,
                &mut n,
                &mut n,
                key.istride,
                key.idist,
                &mut out_n,
                key.ostride,
                key.odist,
                key.kind,
                key.batch,
            )
        };
        if result != 0 {
            return Err(format!("cufftPlanMany failed with status {result}"));
        }
        self.plans.insert(key, handle);
        Ok(handle)
    }

    fn blas(&mut self) -> Result<usize, String> {
        if self.blas != 0 {
            return Ok(self.blas);
        }
        let mut handle = 0usize;
        let result = unsafe { (self.libs.cublas.create)(&mut handle) };
        if result != 0 || handle == 0 {
            return Err(format!("cublasCreate_v2 failed with status {result}"));
        }
        self.blas = handle;
        Ok(handle)
    }
}

impl Drop for State {
    fn drop(&mut self) {
        for (_, plan) in self.plans.drain() {
            unsafe {
                (self.libs.cufft.destroy)(plan);
            }
        }
        if self.blas != 0 {
            unsafe {
                (self.libs.cublas.destroy)(self.blas);
            }
        }
    }
}

struct FftC2cOperator;
struct FftR2cOperator;

fn op_inputs() -> [OperatorInput; 2] {
    [
        OperatorInput::required(TensorElementType::Float32),
        OperatorInput::optional(TensorElementType::Int64),
    ]
}

impl Operator for FftC2cOperator {
    type Kernel<'attr> = Box<dyn Kernel + 'attr>;

    fn name(&self) -> &str {
        "FFT_C2C"
    }

    fn execution_provider_type(&self) -> Option<&str> {
        Some("CUDAExecutionProvider")
    }

    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        op_inputs()
    }

    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }

    fn create_kernel<'attr>(
        &self,
        context: &KernelContext<'attr>,
    ) -> ort::Result<Self::Kernel<'attr>> {
        create_kernel(context)
    }
}

impl Operator for FftR2cOperator {
    type Kernel<'attr> = Box<dyn Kernel + 'attr>;

    fn name(&self) -> &str {
        "FFT_R2C"
    }

    fn execution_provider_type(&self) -> Option<&str> {
        Some("CUDAExecutionProvider")
    }

    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        op_inputs()
    }

    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }

    fn create_kernel<'attr>(
        &self,
        context: &KernelContext<'attr>,
    ) -> ort::Result<Self::Kernel<'attr>> {
        create_kernel(context)
    }
}

fn create_kernel<'attr>(context: &KernelContext<'attr>) -> ort::Result<Box<dyn Kernel + 'attr>> {
    let axis = context.get::<i64>("axis").unwrap_or(-1);
    let onesided = context.get::<i64>("onesided").unwrap_or(0) != 0;
    let inverse = context.get::<i64>("inverse").unwrap_or(0) != 0;
    let libs = libs().map_err(ort::Error::new)?;
    let state = Arc::new(Mutex::new(State::new(libs)));
    Ok(Box::new(move |context: &ComputeContext| {
        compute(context, axis, onesided, inverse, &state)
    }))
}

pub fn domain() -> ort::Result<OperatorDomain> {
    OperatorDomain::new(DOMAIN)?
        .add(FftC2cOperator)?
        .add(FftR2cOperator)
}

fn compute(
    context: &ComputeContext,
    axis: i64,
    onesided: bool,
    inverse: bool,
    state: &Arc<Mutex<State>>,
) -> ort::Result<()> {
    let input = context
        .input(0)?
        .ok_or_else(|| ort::Error::new("FFT is missing its input"))?;
    let input = input.downcast::<DynTensorValueType>()?;
    let dims: Vec<i64> = input.shape().iter().copied().collect();
    if dims.len() != 5 || dims[0] != 1 || dims[1] <= 0 {
        return Err(ort::Error::new(
            "FFT expects [1, channels, height, width, complex]",
        ));
    }
    if inverse && onesided {
        return Err(ort::Error::new("inverse onesided FFT is not supported"));
    }
    let channels = dims[1] as i32;
    let height = dims[2] as i32;
    let width = dims[3] as i32;
    let complex = if onesided && !inverse { 1 } else { 2 };
    if dims[4] != complex {
        return Err(ort::Error::new("FFT input has the wrong complex dimension"));
    }
    let n = match axis {
        2 => height,
        3 => width,
        _ => return Err(ort::Error::new("FFT supports only spatial axes 2 and 3")),
    };
    if n <= 0 {
        return Err(ort::Error::new("FFT input has an empty transform axis"));
    }
    let (batch, istride, idist, ostride, odist, kind) = match axis {
        3 if onesided && !inverse => {
            let k = n / 2 + 1;
            (channels * height, 1, width, 1, k, R2C)
        }
        3 => (channels * height, 1, width, 1, width, C2C),
        2 => {
            // Each channel is a separate H x W plane. A single batch with
            // idist=1 would walk across channel boundaries after W columns.
            let (batch, istride, idist) = axis2_plan(width);
            (batch, istride, idist, width, 1, C2C)
        }
        _ => unreachable!(),
    };
    let out_dims = if onesided && !inverse {
        vec![
            1,
            i64::from(channels),
            i64::from(height),
            i64::from(n / 2 + 1),
            2,
        ]
    } else {
        dims.clone()
    };
    let output = context
        .output(0, out_dims.clone())?
        .ok_or_else(|| ort::Error::new("FFT could not allocate its output"))?;
    let output_value = output.downcast::<DynTensorValueType>()?;
    let stream = context
        .stream()?
        .map(|pointer| pointer.as_ptr().cast::<c_void>());
    let Some(stream) = stream else {
        return Err(ort::Error::new("FFT has no CUDA stream"));
    };

    let mut state = state
        .lock()
        .map_err(|_| ort::Error::new("FFT state is poisoned"))?;
    let key = PlanKey {
        n,
        istride,
        idist,
        ostride,
        odist,
        batch,
        kind,
    };
    let plan = state.plan(key).map_err(ort::Error::new)?;
    let input_ptr = input.data_ptr().cast::<c_void>().cast_mut();
    let raw_output = output_value.ptr() as *mut ort::sys::OrtValue;
    let mut output_ptr = std::ptr::null_mut();
    let status = unsafe { (ort::api().GetTensorMutableData)(raw_output, &mut output_ptr) };
    if !status.0.is_null() {
        return Err(ort::Error::new(
            "could not access the FFT output on the CUDA device",
        ));
    }
    let output_ptr = output_ptr.cast::<c_void>();
    let set_stream_result = unsafe { (state.libs.cufft.set_stream)(plan, stream) };
    if set_stream_result != 0 {
        return Err(ort::Error::new(format!(
            "cufftSetStream failed with status {set_stream_result}"
        )));
    }
    let result = unsafe {
        if kind == R2C {
            (state.libs.cufft.exec_r2c)(plan, input_ptr, output_ptr)
        } else if axis == 2 {
            // The plan is one channel (W columns); run it per channel so the
            // stride stays inside the H x W plane.
            let input_floats = input_ptr.cast::<f32>();
            let output_floats = output_ptr.cast::<f32>();
            let channel_floats = (axis2_channel_complex(height, width) * 2) as isize;
            let mut status = 0;
            for channel in 0..channels {
                let offset = (channel as isize) * channel_floats;
                status = (state.libs.cufft.exec_c2c)(
                    plan,
                    input_floats.offset(offset).cast::<c_void>(),
                    output_floats.offset(offset).cast::<c_void>(),
                    if inverse { INVERSE } else { FORWARD },
                );
                if status != 0 {
                    break;
                }
            }
            status
        } else {
            (state.libs.cufft.exec_c2c)(
                plan,
                input_ptr,
                output_ptr,
                if inverse { INVERSE } else { FORWARD },
            )
        }
    };
    if result != 0 {
        return Err(ort::Error::new(format!(
            "cuFFT execution failed with status {result}"
        )));
    }
    if inverse {
        let blas = state.blas().map_err(ort::Error::new)?;
        let set_blas_stream = unsafe { (state.libs.cublas.set_stream)(blas, stream) };
        if set_blas_stream != 0 {
            return Err(ort::Error::new(format!(
                "cublasSetStream failed with status {set_blas_stream}"
            )));
        }
        let scale = 1.0 / n as f32;
        let count = i32::try_from(out_dims.iter().product::<i64>() / 2)
            .map_err(|_| ort::Error::new("FFT output is too large"))?;
        let result = unsafe {
            (state.libs.cublas.scale)(blas, 2 * count, &scale, output_ptr.cast::<f32>(), 1)
        };
        if result != 0 {
            return Err(ort::Error::new(format!(
                "cuBLAS normalization failed with status {result}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_domain_registers() {
        if super::super::runtime().is_err() {
            return;
        }
        let _ = domain();
    }

    #[test]
    fn axis2_plan_advances_by_channel_planes() {
        let (batch, istride, idist) = axis2_plan(4);
        assert_eq!((batch, istride, idist), (4, 4, 1));
        let plane = axis2_channel_complex(3, 4);
        assert_eq!(plane, 12);
        let offsets = |channel: usize, column: usize| {
            (0..3)
                .map(|height| channel * plane + column + height * 4)
                .collect::<Vec<_>>()
        };
        assert_eq!(offsets(0, 3), [3, 7, 11]);
        assert_eq!(offsets(1, 0), [12, 16, 20]);
    }
}
