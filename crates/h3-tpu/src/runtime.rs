//! What executes a StableHLO program: a PJRT plugin (`libtpu.so` on a TPU
//! VM, XLA's CPU plugin anywhere) or the jaxlib bridge.

use crate::bridge::Bridge;
use crate::hlo::El;
use crate::pjrt;
use std::rc::Rc;

pub enum Runtime {
    Pjrt(Rc<pjrt::Client>),
    Bridge(Rc<Bridge>),
}

/// A device tensor. Dropping it frees the device memory.
pub enum Dev {
    Pjrt(pjrt::Buffer),
    Bridge { rt: Rc<Bridge>, id: u32 },
}

impl Drop for Dev {
    fn drop(&mut self) {
        if let Dev::Bridge { rt, id } = self {
            rt.free(*id);
        }
    }
}

pub enum Exe {
    Pjrt(pjrt::Executable),
    Bridge(u32),
}

fn pjrt_type(el: El) -> pjrt::sys::PJRT_Buffer_Type {
    match el {
        El::F32 => pjrt::F32,
        El::Bf16 => pjrt::BF16,
        El::I32 => pjrt::S32,
        El::Bool => unreachable!("no boolean buffers"),
    }
}

fn bridge_type(el: El) -> u8 {
    match el {
        El::F32 => 0,
        El::Bf16 => 1,
        El::I32 => 2,
        El::Bool => unreachable!("no boolean buffers"),
    }
}

impl Runtime {
    pub fn platform(&self) -> String {
        match self {
            Runtime::Pjrt(c) => {
                let (major, minor) = c.api.version();
                format!(
                    "{} device {} of {} (PJRT {major}.{minor}, {})",
                    c.platform,
                    c.device(),
                    c.num_devices(),
                    c.api.path
                )
            }
            Runtime::Bridge(b) => b.platform.clone(),
        }
    }

    /// Whether the device is a TPU (decides the default precision).
    pub fn is_tpu(&self) -> bool {
        matches!(self, Runtime::Pjrt(c) if c.platform.eq_ignore_ascii_case("tpu"))
    }

    pub fn compile(&self, mlir: &str) -> Result<Exe, String> {
        match self {
            Runtime::Pjrt(c) => c.compile(mlir.as_bytes()).map(Exe::Pjrt),
            Runtime::Bridge(b) => b.compile(mlir).map(Exe::Bridge),
        }
    }

    pub fn put(&self, el: El, dims: &[usize], bytes: &[u8]) -> Result<Dev, String> {
        debug_assert_eq!(bytes.len(), dims.iter().product::<usize>() * el.bytes());
        match self {
            Runtime::Pjrt(c) => {
                let d: Vec<i64> = dims.iter().map(|&x| x as i64).collect();
                c.buffer(bytes, pjrt_type(el), &d).map(Dev::Pjrt)
            }
            Runtime::Bridge(b) => Ok(Dev::Bridge {
                rt: b.clone(),
                id: b.put(bridge_type(el), dims, bytes)?,
            }),
        }
    }

    pub fn get(&self, dev: &Dev, dst: &mut [u8]) -> Result<(), String> {
        match dev {
            Dev::Pjrt(b) => b.to_host(dst),
            Dev::Bridge { rt, id } => rt.get(*id, dst),
        }
    }

    /// `donor[i]`: the program marks argument `i` as reusable for an output.
    /// `donate[i]`: the caller gives the buffer up (it holds the only handle).
    pub fn execute(
        &self,
        exe: &Exe,
        inputs: &[&Dev],
        donor: &[bool],
        donate: &[bool],
        outputs: usize,
        wait: bool,
    ) -> Result<Vec<Dev>, String> {
        match (self, exe) {
            (Runtime::Pjrt(_), Exe::Pjrt(e)) => {
                let bufs: Vec<&pjrt::Buffer> = inputs
                    .iter()
                    .map(|d| match d {
                        Dev::Pjrt(b) => b,
                        Dev::Bridge { .. } => unreachable!("bridge buffer on a PJRT runtime"),
                    })
                    .collect();
                let give: Vec<bool> = donor.iter().zip(donate).map(|(a, b)| *a && *b).collect();
                Ok(e.execute(&bufs, &give, outputs, wait)?
                    .into_iter()
                    .map(Dev::Pjrt)
                    .collect())
            }
            (Runtime::Bridge(b), Exe::Bridge(e)) => {
                let args: Vec<(u32, bool)> = inputs
                    .iter()
                    .enumerate()
                    .map(|(i, d)| match d {
                        Dev::Bridge { id, .. } => (*id, donor[i] && !donate[i]),
                        Dev::Pjrt(_) => unreachable!("PJRT buffer on the bridge"),
                    })
                    .collect();
                let out = b.execute(*e, &args)?;
                if out.len() != outputs {
                    return Err(format!(
                        "program returned {} values, expected {outputs}",
                        out.len()
                    ));
                }
                Ok(out
                    .into_iter()
                    .map(|id| Dev::Bridge { rt: b.clone(), id })
                    .collect())
            }
            _ => unreachable!("executable from another runtime"),
        }
    }

    /// Wait until `dev` exists on the device (timing only).
    pub fn ready(&self, dev: &Dev) -> Result<(), String> {
        match dev {
            Dev::Pjrt(b) => b.ready(),
            Dev::Bridge { .. } => Ok(()),
        }
    }

    /// Free device bytes, where the plugin reports a limit.
    pub fn memory_free(&self) -> Option<usize> {
        match self {
            Runtime::Pjrt(c) => c.memory().map(|(used, limit)| limit.saturating_sub(used)),
            Runtime::Bridge(_) => None,
        }
    }
}
