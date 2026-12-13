//! The jaxlib stand-in for a PJRT plugin (`scripts/tpu/xla_bridge.py`): the
//! same StableHLO programs, compiled and run by XLA's CPU client in a child
//! process. For machines with no plugin; see the script for the protocol.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct Bridge {
    io: RefCell<(ChildStdin, ChildStdout)>,
    child: RefCell<Child>,
    pub platform: String,
}

impl Bridge {
    /// `command` is split on whitespace (`python3 scripts/tpu/xla_bridge.py`).
    pub fn spawn(command: &str) -> Result<Bridge, String> {
        let mut parts = command.split_whitespace();
        let prog = parts.next().ok_or("H3_TPU_BRIDGE is empty")?;
        let mut child = Command::new(prog)
            .args(parts)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start the XLA bridge `{command}`: {e}"))?;
        let io = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
        let mut b = Bridge {
            io: RefCell::new(io),
            child: RefCell::new(child),
            platform: String::new(),
        };
        let name = b
            .call(b"N", |r| {
                let n = read_u32(r)? as usize;
                read_bytes(r, n)
            })
            .map_err(|e| {
                format!("the XLA bridge `{command}` did not answer (is jax installed?): {e}")
            })?;
        b.platform = String::from_utf8_lossy(&name).into_owned();
        Ok(b)
    }

    fn call<T>(
        &self,
        req: &[u8],
        reply: impl FnOnce(&mut ChildStdout) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut io = self.io.borrow_mut();
        io.0.write_all(req).map_err(|e| e.to_string())?;
        io.0.flush().map_err(|e| e.to_string())?;
        let mut st = [0u8; 1];
        io.1.read_exact(&mut st)
            .map_err(|e| format!("bridge closed: {e}"))?;
        if st[0] != 0 {
            let n = read_u32(&mut io.1)? as usize;
            return Err(String::from_utf8_lossy(&read_bytes(&mut io.1, n)?).into_owned());
        }
        reply(&mut io.1)
    }

    pub fn compile(&self, mlir: &str) -> Result<u32, String> {
        let mut req = vec![b'C'];
        req.extend((mlir.len() as u32).to_le_bytes());
        req.extend(mlir.as_bytes());
        self.call(&req, read_u32)
    }

    /// `el`: 0 f32, 1 bf16, 2 i32. `dims` has one or two entries.
    pub fn put(&self, el: u8, dims: &[usize], bytes: &[u8]) -> Result<u32, String> {
        let mut req = Vec::with_capacity(bytes.len() + 16);
        if dims.len() == 1 {
            req.push(b'P');
            req.push(el);
            req.extend((dims[0] as u64).to_le_bytes());
        } else {
            req.push(b'Q');
            req.push(el);
            req.extend((dims[0] as u32).to_le_bytes());
            req.extend((dims[1] as u32).to_le_bytes());
        }
        req.extend(bytes);
        self.call(&req, read_u32)
    }

    pub fn execute(&self, exe: u32, args: &[(u32, bool)]) -> Result<Vec<u32>, String> {
        let mut req = vec![b'X'];
        req.extend(exe.to_le_bytes());
        req.extend((args.len() as u32).to_le_bytes());
        for (id, copy) in args {
            req.extend(id.to_le_bytes());
            req.push(*copy as u8);
        }
        self.call(&req, |r| {
            let n = read_u32(r)?;
            (0..n).map(|_| read_u32(r)).collect()
        })
    }

    pub fn get(&self, id: u32, dst: &mut [u8]) -> Result<(), String> {
        let mut req = vec![b'G'];
        req.extend(id.to_le_bytes());
        self.call(&req, |r| {
            let mut n = [0u8; 8];
            r.read_exact(&mut n).map_err(|e| e.to_string())?;
            let n = u64::from_le_bytes(n) as usize;
            if n != dst.len() {
                return Err(format!(
                    "bridge buffer holds {n} bytes, expected {}",
                    dst.len()
                ));
            }
            r.read_exact(dst).map_err(|e| e.to_string())
        })
    }

    pub fn free(&self, id: u32) {
        let mut req = vec![b'F'];
        req.extend(id.to_le_bytes());
        if let Ok(mut io) = self.io.try_borrow_mut() {
            let _ = io.0.write_all(&req);
        }
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        let mut c = self.child.borrow_mut();
        let _ = c.kill();
        let _ = c.wait();
    }
}

fn read_u32(r: &mut ChildStdout) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_bytes(r: &mut ChildStdout, n: usize) -> Result<Vec<u8>, String> {
    let mut b = vec![0u8; n];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b)
}
