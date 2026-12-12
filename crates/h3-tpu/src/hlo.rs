//! A StableHLO text emitter: just enough of the op set to lower
//! `h3_core::Backend`, written in MLIR's generic operation form (the form
//! every StableHLO parser accepts, pretty-printer changes notwithstanding).
//!
//! Values carry their static type, so shape mistakes fail here, in Rust, with
//! the op's name, rather than in a remote compiler.

use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum El {
    F32,
    Bf16,
    I32,
    Bool,
}

impl El {
    pub fn name(self) -> &'static str {
        match self {
            El::F32 => "f32",
            El::Bf16 => "bf16",
            El::I32 => "i32",
            El::Bool => "i1",
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            El::F32 | El::I32 => 4,
            El::Bf16 => 2,
            El::Bool => 1,
        }
    }
}

pub fn ty(dims: &[usize], el: El) -> String {
    let mut s = String::from("tensor<");
    for d in dims {
        write!(s, "{d}x").unwrap();
    }
    s.push_str(el.name());
    s.push('>');
    s
}

/// An SSA value.
#[derive(Debug, Clone)]
pub struct V {
    pub id: String,
    pub dims: Vec<usize>,
    pub el: El,
}

impl V {
    pub fn ty(&self) -> String {
        ty(&self.dims, self.el)
    }
    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn rank(&self) -> usize {
        self.dims.len()
    }
}

fn arr(v: &[usize]) -> String {
    if v.is_empty() {
        return "array<i64>".to_string();
    }
    let s: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("array<i64: {}>", s.join(", "))
}

fn list(v: &[usize]) -> String {
    let s: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("[{}]", s.join(", "))
}

/// One `func.func @main`.
#[derive(Default)]
pub struct F {
    args: Vec<(V, bool)>,
    body: String,
    next: usize,
}

impl F {
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare the next argument; `donor` marks it as reusable for an output
    /// (`jax.buffer_donor`, XLA's input/output aliasing).
    pub fn arg(&mut self, dims: &[usize], el: El, donor: bool) -> V {
        let v = V {
            id: format!("%a{}", self.args.len()),
            dims: dims.to_vec(),
            el,
        };
        self.args.push((v.clone(), donor));
        v
    }

    fn fresh(&mut self, dims: &[usize], el: El) -> V {
        self.next += 1;
        V {
            id: format!("%{}", self.next),
            dims: dims.to_vec(),
            el,
        }
    }

    /// `%r = "op"(ins) {attrs} : (in types) -> out type`.
    pub fn op(&mut self, name: &str, ins: &[&V], attrs: &str, dims: &[usize], el: El) -> V {
        let out = self.fresh(dims, el);
        let ids: Vec<&str> = ins.iter().map(|v| v.id.as_str()).collect();
        let tys: Vec<String> = ins.iter().map(|v| v.ty()).collect();
        let attrs = if attrs.is_empty() {
            String::new()
        } else {
            format!(" {{{attrs}}}")
        };
        writeln!(
            self.body,
            "    {} = \"{name}\"({}){attrs} : ({}) -> {}",
            out.id,
            ids.join(", "),
            tys.join(", "),
            out.ty()
        )
        .unwrap();
        out
    }

    pub fn finish(self, outs: &[V]) -> String {
        let args: Vec<String> = self
            .args
            .iter()
            .map(|(v, donor)| {
                format!(
                    "{}: {}{}",
                    v.id,
                    v.ty(),
                    if *donor {
                        " {jax.buffer_donor = true}"
                    } else {
                        ""
                    }
                )
            })
            .collect();
        let tys: Vec<String> = outs.iter().map(|v| v.ty()).collect();
        let ids: Vec<&str> = outs.iter().map(|v| v.id.as_str()).collect();
        format!(
            "module @h3 {{\n  func.func public @main({}) -> ({}) {{\n{}    return {} : {}\n  }}\n}}\n",
            args.join(", "),
            tys.join(", "),
            self.body,
            ids.join(", "),
            tys.join(", ")
        )
    }

    // ---- constants ---------------------------------------------------------
    /// An f32 splat, bit-exact (hex literal).
    pub fn cf(&mut self, x: f32, dims: &[usize]) -> V {
        let t = ty(dims, El::F32);
        self.op(
            "stablehlo.constant",
            &[],
            &format!("value = dense<0x{:08X}> : {t}", x.to_bits()),
            dims,
            El::F32,
        )
    }
    pub fn ci(&mut self, x: i32, dims: &[usize]) -> V {
        let t = ty(dims, El::I32);
        self.op(
            "stablehlo.constant",
            &[],
            &format!("value = dense<{x}> : {t}"),
            dims,
            El::I32,
        )
    }
    /// A 1-D i32 constant.
    pub fn ci_vec(&mut self, v: &[i32]) -> V {
        let s: Vec<String> = v.iter().map(|x| x.to_string()).collect();
        let t = ty(&[v.len()], El::I32);
        self.op(
            "stablehlo.constant",
            &[],
            &format!("value = dense<[{}]> : {t}", s.join(", ")),
            &[v.len()],
            El::I32,
        )
    }
    /// A 1-D f32 constant, bit-exact.
    pub fn cf_vec(&mut self, v: &[f32]) -> V {
        // Nine significant digits round-trip an f32; MLIR's float literal
        // needs the decimal point.
        let s: Vec<String> = v.iter().map(|x| format!("{x:.9e}")).collect();
        let t = ty(&[v.len()], El::F32);
        self.op(
            "stablehlo.constant",
            &[],
            &format!("value = dense<[{}]> : {t}", s.join(", ")),
            &[v.len()],
            El::F32,
        )
    }
    pub fn iota(&mut self, dims: &[usize], dim: usize) -> V {
        self.op(
            "stablehlo.iota",
            &[],
            &format!("iota_dimension = {dim} : i64"),
            dims,
            El::I32,
        )
    }

    // ---- shape -------------------------------------------------------------
    pub fn reshape(&mut self, v: &V, dims: &[usize]) -> V {
        assert_eq!(
            v.len(),
            dims.iter().product::<usize>(),
            "reshape {:?} -> {dims:?}",
            v.dims
        );
        if v.dims == dims {
            return v.clone();
        }
        self.op("stablehlo.reshape", &[v], "", dims, v.el)
    }
    pub fn transpose(&mut self, v: &V, perm: &[usize]) -> V {
        let dims: Vec<usize> = perm.iter().map(|&p| v.dims[p]).collect();
        self.op(
            "stablehlo.transpose",
            &[v],
            &format!("permutation = {}", arr(perm)),
            &dims,
            v.el,
        )
    }
    /// Static slice `[lo, hi)` per dimension, stride 1.
    pub fn slice(&mut self, v: &V, lo: &[usize], hi: &[usize]) -> V {
        assert!(
            lo.iter()
                .zip(hi)
                .zip(&v.dims)
                .all(|((l, h), d)| l <= h && h <= d),
            "slice {lo:?}..{hi:?} of {:?}",
            v.dims
        );
        let dims: Vec<usize> = lo.iter().zip(hi).map(|(l, h)| h - l).collect();
        if dims == v.dims {
            return v.clone();
        }
        let ones = vec![1; lo.len()];
        self.op(
            "stablehlo.slice",
            &[v],
            &format!(
                "start_indices = {}, limit_indices = {}, strides = {}",
                arr(lo),
                arr(hi),
                arr(&ones)
            ),
            &dims,
            v.el,
        )
    }
    /// Slice one axis.
    pub fn slice_axis(&mut self, v: &V, axis: usize, lo: usize, hi: usize) -> V {
        let mut l = vec![0; v.rank()];
        let mut h = v.dims.clone();
        l[axis] = lo;
        h[axis] = hi;
        self.slice(v, &l, &h)
    }
    /// `v[starts .. starts + sizes]` with runtime scalar i32 starts.
    pub fn dyn_slice(&mut self, v: &V, starts: &[&V], sizes: &[usize]) -> V {
        let mut ins = vec![v];
        ins.extend_from_slice(starts);
        self.op(
            "stablehlo.dynamic_slice",
            &ins,
            &format!("slice_sizes = {}", arr(sizes)),
            sizes,
            v.el,
        )
    }
    /// `v` with `upd` written at runtime scalar i32 starts.
    pub fn dyn_update(&mut self, v: &V, upd: &V, starts: &[&V]) -> V {
        assert_eq!(v.el, upd.el);
        let mut ins = vec![v, upd];
        ins.extend_from_slice(starts);
        self.op("stablehlo.dynamic_update_slice", &ins, "", &v.dims, v.el)
    }
    pub fn concat(&mut self, vs: &[&V], axis: usize) -> V {
        if vs.len() == 1 {
            return vs[0].clone();
        }
        let mut dims = vs[0].dims.clone();
        dims[axis] = vs.iter().map(|v| v.dims[axis]).sum();
        self.op(
            "stablehlo.concatenate",
            vs,
            &format!("dimension = {axis} : i64"),
            &dims,
            vs[0].el,
        )
    }
    pub fn reverse(&mut self, v: &V, axis: usize) -> V {
        self.op(
            "stablehlo.reverse",
            &[v],
            &format!("dimensions = {}", arr(&[axis])),
            &v.dims,
            v.el,
        )
    }
    /// Broadcast with operand dimension `i` mapped to result dimension `map[i]`.
    pub fn broadcast(&mut self, v: &V, dims: &[usize], map: &[usize]) -> V {
        if v.dims == dims {
            return v.clone();
        }
        self.op(
            "stablehlo.broadcast_in_dim",
            &[v],
            &format!("broadcast_dimensions = {}", arr(map)),
            dims,
            v.el,
        )
    }
    /// NumPy broadcasting to `dims` (right-aligned).
    pub fn bc(&mut self, v: &V, dims: &[usize]) -> V {
        let off = dims.len() - v.rank();
        let map: Vec<usize> = (off..dims.len()).collect();
        self.broadcast(v, dims, &map)
    }
    pub fn convert(&mut self, v: &V, el: El) -> V {
        if v.el == el {
            return v.clone();
        }
        self.op("stablehlo.convert", &[v], "", &v.dims, el)
    }
    /// Zero padding (negative-free), no interior padding.
    pub fn pad(&mut self, v: &V, lo: &[usize], hi: &[usize]) -> V {
        if lo.iter().chain(hi).all(|&p| p == 0) {
            return v.clone();
        }
        let zero = match v.el {
            El::I32 => self.ci(0, &[]),
            _ => {
                let z = self.cf(0.0, &[]);
                self.convert(&z, v.el)
            }
        };
        let dims: Vec<usize> = v
            .dims
            .iter()
            .zip(lo)
            .zip(hi)
            .map(|((d, l), h)| d + l + h)
            .collect();
        let zeros = vec![0; lo.len()];
        self.op(
            "stablehlo.pad",
            &[v, &zero],
            &format!(
                "edge_padding_low = {}, edge_padding_high = {}, interior_padding = {}",
                arr(lo),
                arr(hi),
                arr(&zeros)
            ),
            &dims,
            v.el,
        )
    }
    /// PyTorch `reflect` padding along one axis.
    pub fn reflect_pad(&mut self, v: &V, axis: usize, lo: usize, hi: usize) -> V {
        if lo == 0 && hi == 0 {
            return v.clone();
        }
        let n = v.dims[axis];
        assert!(
            lo < n && hi < n,
            "reflect pad {lo}/{hi} needs a dimension over them ({n})"
        );
        let mut parts = Vec::new();
        if lo > 0 {
            let s = self.slice_axis(v, axis, 1, 1 + lo);
            parts.push(self.reverse(&s, axis));
        }
        parts.push(v.clone());
        if hi > 0 {
            let s = self.slice_axis(v, axis, n - 1 - hi, n - 1);
            parts.push(self.reverse(&s, axis));
        }
        let refs: Vec<&V> = parts.iter().collect();
        self.concat(&refs, axis)
    }

    // ---- arithmetic --------------------------------------------------------
    /// Elementwise binary op; the lower-rank side broadcasts NumPy-style.
    pub fn bin(&mut self, name: &str, a: &V, b: &V) -> V {
        let dims = if a.len() >= b.len() && a.rank() >= b.rank() {
            a.dims.clone()
        } else {
            b.dims.clone()
        };
        let (a, b) = (self.bc(a, &dims), self.bc(b, &dims));
        self.op(&format!("stablehlo.{name}"), &[&a, &b], "", &dims, a.el)
    }
    pub fn add(&mut self, a: &V, b: &V) -> V {
        self.bin("add", a, b)
    }
    pub fn sub(&mut self, a: &V, b: &V) -> V {
        self.bin("subtract", a, b)
    }
    pub fn mul(&mut self, a: &V, b: &V) -> V {
        self.bin("multiply", a, b)
    }
    pub fn div(&mut self, a: &V, b: &V) -> V {
        self.bin("divide", a, b)
    }
    pub fn max(&mut self, a: &V, b: &V) -> V {
        self.bin("maximum", a, b)
    }
    pub fn min(&mut self, a: &V, b: &V) -> V {
        self.bin("minimum", a, b)
    }
    /// `a · s` / `a + s` with a compile-time scalar.
    pub fn mulf(&mut self, a: &V, s: f32) -> V {
        let c = self.cf(s, &[]);
        self.mul(a, &c)
    }
    pub fn addf(&mut self, a: &V, s: f32) -> V {
        let c = self.cf(s, &[]);
        self.add(a, &c)
    }
    pub fn un(&mut self, name: &str, a: &V) -> V {
        self.op(&format!("stablehlo.{name}"), &[a], "", &a.dims, a.el)
    }
    pub fn erf(&mut self, a: &V) -> V {
        self.op("chlo.erf", &[a], "", &a.dims, a.el)
    }
    /// `dir` is one of EQ NE GE GT LE LT.
    pub fn cmp(&mut self, a: &V, b: &V, dir: &str) -> V {
        let dims = if a.len() >= b.len() && a.rank() >= b.rank() {
            a.dims.clone()
        } else {
            b.dims.clone()
        };
        let (a, b) = (self.bc(a, &dims), self.bc(b, &dims));
        self.op(
            "stablehlo.compare",
            &[&a, &b],
            &format!("comparison_direction = #stablehlo<comparison_direction {dir}>"),
            &dims,
            El::Bool,
        )
    }
    pub fn select(&mut self, c: &V, a: &V, b: &V) -> V {
        let dims = a.dims.clone();
        let c = self.bc(c, &dims);
        let b = self.bc(b, &dims);
        self.op("stablehlo.select", &[&c, a, &b], "", &dims, a.el)
    }

    fn reduce(&mut self, name: &str, v: &V, init: &V, axes: &[usize]) -> V {
        let dims: Vec<usize> = v
            .dims
            .iter()
            .enumerate()
            .filter(|(i, _)| !axes.contains(i))
            .map(|(_, d)| *d)
            .collect();
        let out = self.fresh(&dims, v.el);
        let s = ty(&[], v.el);
        self.next += 1;
        let n = self.next;
        writeln!(
            self.body,
            "    {} = \"stablehlo.reduce\"({}, {}) ({{\n      ^bb0(%l{n}: {s}, %r{n}: {s}):\n        %s{n} = \"stablehlo.{name}\"(%l{n}, %r{n}) : ({s}, {s}) -> {s}\n        \"stablehlo.return\"(%s{n}) : ({s}) -> ()\n    }}) {{dimensions = {}}} : ({}, {s}) -> {}",
            out.id,
            v.id,
            init.id,
            arr(axes),
            v.ty(),
            out.ty()
        )
        .unwrap();
        out
    }
    /// Sum over `axes` (removed from the shape).
    pub fn sum(&mut self, v: &V, axes: &[usize]) -> V {
        let z = self.cf(0.0, &[]);
        self.reduce("add", v, &z, axes)
    }
    pub fn reduce_max(&mut self, v: &V, axes: &[usize]) -> V {
        let z = self.cf(f32::NEG_INFINITY, &[]);
        self.reduce("maximum", v, &z, axes)
    }
    /// A reduced value reshaped so it broadcasts against its source.
    pub fn keep(&mut self, r: &V, like: &V, axes: &[usize]) -> V {
        let dims: Vec<usize> = like
            .dims
            .iter()
            .enumerate()
            .map(|(i, d)| if axes.contains(&i) { 1 } else { *d })
            .collect();
        self.reshape(r, &dims)
    }

    /// `dot_general`: f32 operands at `HIGHEST` precision (`precision`);
    /// batch dimensions first in the result, then the free
    /// dimensions of `a`, then those of `b`.
    pub fn dot(
        &mut self,
        a: &V,
        b: &V,
        batch: &[(usize, usize)],
        contract: &[(usize, usize)],
    ) -> V {
        assert_eq!(a.el, b.el, "dot_general operands share an element type");
        let (ab, bb): (Vec<usize>, Vec<usize>) = batch.iter().copied().unzip();
        let (ac, bc): (Vec<usize>, Vec<usize>) = contract.iter().copied().unzip();
        let mut dims: Vec<usize> = ab.iter().map(|&i| a.dims[i]).collect();
        for (i, d) in a.dims.iter().enumerate() {
            if !ab.contains(&i) && !ac.contains(&i) {
                dims.push(*d);
            }
        }
        for (i, d) in b.dims.iter().enumerate() {
            if !bb.contains(&i) && !bc.contains(&i) {
                dims.push(*d);
            }
        }
        self.op(
            "stablehlo.dot_general",
            &[a, b],
            &format!(
                "dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = {}, rhs_batching_dimensions = {}, lhs_contracting_dimensions = {}, rhs_contracting_dimensions = {}>{}",
                list(&ab),
                list(&bb),
                list(&ac),
                list(&bc),
                precision(a.el)
            ),
            &dims,
            a.el,
        )
    }

    /// N-d convolution, `x` `[b, c, spatial…]`, `w` `[o, i, spatial…]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &mut self,
        x: &V,
        w: &V,
        stride: &[usize],
        pad: &[(i64, i64)],
        lhs_dilation: &[usize],
        rhs_dilation: &[usize],
        groups: usize,
    ) -> V {
        assert_eq!(x.el, w.el, "convolution operands share an element type");
        let n = x.rank() - 2;
        let sp: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let sp = sp.join(", ");
        let mut dims = vec![x.dims[0], w.dims[0]];
        for i in 0..n {
            let inp = (x.dims[2 + i] as i64 - 1) * lhs_dilation[i] as i64 + 1 + pad[i].0 + pad[i].1;
            let k = (w.dims[2 + i] as i64 - 1) * rhs_dilation[i] as i64 + 1;
            assert!(inp >= k, "convolution window larger than its padded input");
            dims.push(((inp - k) / stride[i] as i64 + 1) as usize);
        }
        let pads: Vec<String> = pad.iter().map(|(l, h)| format!("[{l}, {h}]")).collect();
        self.op(
            "stablehlo.convolution",
            &[x, w],
            &format!(
                "batch_group_count = 1 : i64, dimension_numbers = #stablehlo.conv<[b, f, {sp}]x[o, i, {sp}]->[b, f, {sp}]>, feature_group_count = {groups} : i64, padding = dense<[{}]> : tensor<{n}x2xi64>, window_strides = {}, lhs_dilation = {}, rhs_dilation = {}{}",
                pads.join(", "),
                arr(stride),
                arr(lhs_dilation),
                arr(rhs_dilation),
                precision(x.el)
            ),
            &dims,
            x.el,
        )
    }

    /// The `k` largest values along the last axis, descending (`chlo.top_k`;
    /// the indices result is dropped).
    pub fn top_k_values(&mut self, v: &V, k: usize) -> V {
        let mut dims = v.dims.clone();
        *dims.last_mut().expect("top_k of a scalar") = k;
        self.next += 1;
        let n = self.next;
        writeln!(
            self.body,
            "    %{n}:2 = \"chlo.top_k\"({}) {{k = {k} : i64}} : ({}) -> ({}, {})",
            v.id,
            v.ty(),
            ty(&dims, v.el),
            ty(&dims, El::I32)
        )
        .unwrap();
        V {
            id: format!("%{n}#0"),
            dims,
            el: v.el,
        }
    }

    /// `v` indexed along `axis` by a 1-D i32 tensor (`index_select`).
    pub fn take(&mut self, v: &V, axis: usize, idx: &V) -> V {
        assert_eq!(idx.rank(), 1);
        let n = idx.dims[0];
        let idx2 = self.reshape(idx, &[n, 1]);
        let offset: Vec<usize> = (0..v.rank()).filter(|&i| i != axis).collect();
        let mut sizes = v.dims.clone();
        sizes[axis] = 1;
        let mut dims = v.dims.clone();
        dims[axis] = n;
        self.op(
            "stablehlo.gather",
            &[v, &idx2],
            &format!(
                "dimension_numbers = #stablehlo.gather<offset_dims = {}, collapsed_slice_dims = {}, start_index_map = {}, index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = {}",
                list(&offset),
                list(&[axis]),
                list(&[axis]),
                arr(&sizes)
            ),
            &dims,
            v.el,
        )
    }
}

/// The `precision_config` of a `dot_general` / `convolution` with operands of
/// type `el`. A TPU's default precision multiplies f32 operands in one bf16
/// pass (~3 significant digits: the f32 checks sat at 2–9e-3 against 2e-3 on
/// a v5e, `docs/runs/2026-12-12-gcp-tpu-v5e-ondemand`), and attention's f32
/// dots in bf16 mode would be bf16 dots; `HIGHEST` is the f32 product. XLA's
/// CPU client computes f32 either way. bf16 operands keep the default.
fn precision(el: El) -> &'static str {
    if el == El::F32 {
        ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_and_shapes() {
        let mut f = F::new();
        let a = f.arg(&[2, 3, 4], El::F32, true);
        let b = f.arg(&[2, 4, 5], El::F32, false);
        let d = f.dot(&a, &b, &[(0, 0)], &[(2, 1)]);
        assert_eq!(d.dims, vec![2, 3, 5]);
        let s = f.sum(&d, &[1]);
        assert_eq!(s.dims, vec![2, 5]);
        let k = f.keep(&s, &d, &[1]);
        assert_eq!(k.dims, vec![2, 1, 5]);
        let t = f.transpose(&d, &[2, 0, 1]);
        assert_eq!(t.dims, vec![5, 2, 3]);
        let text = f.finish(&[t]);
        assert!(text.contains("%a0: tensor<2x3x4xf32> {jax.buffer_donor = true}"));
        assert!(text.contains("-> (tensor<5x2x3xf32>)"));
    }

    #[test]
    fn convolution_output_dims() {
        let mut f = F::new();
        let x = f.arg(&[1, 4, 7, 9, 9], El::F32, false);
        let w = f.arg(&[8, 4, 3, 3, 3], El::F32, false);
        let y = f.conv(
            &x,
            &w,
            &[1, 2, 2],
            &[(2, 0), (1, 1), (1, 1)],
            &[1, 1, 1],
            &[1, 1, 1],
            1,
        );
        assert_eq!(y.dims, vec![1, 8, 7, 5, 5]);
    }

    #[test]
    fn f32_products_ask_for_highest_precision() {
        const HIGHEST: &str =
            "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]";
        for (el, expect) in [(El::F32, true), (El::Bf16, false)] {
            let mut f = F::new();
            let a = f.arg(&[3, 4], el, false);
            let b = f.arg(&[4, 5], el, false);
            let d = f.dot(&a, &b, &[], &[(1, 0)]);
            let x = f.arg(&[1, 2, 6], el, false);
            let w = f.arg(&[3, 2, 3], el, false);
            let y = f.conv(&x, &w, &[1], &[(1, 1)], &[1], &[1], 1);
            let text = f.finish(&[d, y]);
            assert_eq!(
                text.matches(HIGHEST).count(),
                if expect { 2 } else { 0 },
                "{el:?}:\n{text}"
            );
        }
    }
}
