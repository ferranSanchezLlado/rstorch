//! Convolution and its gradients as matrix products, for the GPU backends.

use super::conv_geometry::Conv2dGeometry;
use super::{Conv2dParams, ConvOp};
use crate::layout::Layout;

/// The arguments of the `conv_gemm` kernels: a convolution or one of its
/// gradients as `out[batch] = lhs @ unfold(rhs[batch])`.
///
/// With `W` the weight, `X` the input, `G` the output cotangent, and a row of the
/// unfolded matrix per element that one output element sums over:
///
/// ```text
/// output[n][oc, (oh, ow)]          = W[oc, (ic, kh, kw)] @ X[n] unfolded
/// input_grad[n][ic, (ih, iw)]      = W[ic, (oc, kh, kw)] @ G[n] unfolded
/// weight_grad[oc, (ic, kh, kw)]    = G[oc, (n, oh, ow)]  @ X unfolded
/// ```
///
/// The CPU's `im2col` writes the unfolded matrix out. Here it would be the image
/// `kernel_h * kernel_w` times over, so each group of threads instead computes the
/// tile it is about to multiply. That leaves two pieces of scratch memory: a
/// bounded number of tiles of partial weight gradients, and a dense copy of
/// `lhs` if its last two axes are not dense. The input gradient likewise reads
/// the cotangent through the inverse window rather than folding a product back.
/// Every output element is summed in F32, in an order that only depends on the
/// shapes, and rounded once.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ConvProduct {
    pub(crate) lhs_offset: u64,
    pub(crate) rhs_offset: u64,
    pub(crate) rhs_batch: u64,
    pub(crate) lhs_row: u32,
    pub(crate) lhs_outer: u32,
    pub(crate) rhs_depth: u32,
    pub(crate) rhs_col: u32,
    pub(crate) rhs_y: u32,
    pub(crate) rhs_x: u32,
    pub(crate) m: u32,
    pub(crate) k: u32,
    pub(crate) n: u32,
    /// Depth of the partial product each layer of groups computes, or zero if
    /// a layer is a batch item.
    pub(crate) split: u32,
    pub(crate) depth_grid: [u32; 2],
    pub(crate) col_grid: [u32; 2],
    pub(crate) depth_step: [i32; 2],
    pub(crate) col_step: [i32; 2],
    pub(crate) origin: [i32; 2],
    pub(crate) size: [i32; 2],
    pub(crate) divisor: [i32; 2],
}

impl ConvProduct {
    /// The product for `op`, or `None` if a count, or a distance within an
    /// operand, is past the kernels' 32 bits. `lhs` must be dense along its last
    /// two axes.
    pub(crate) fn new(
        op: ConvOp,
        geometry: &Conv2dGeometry,
        params: &Conv2dParams,
        lhs: &Layout,
        rhs: &Layout,
    ) -> Option<ConvProduct> {
        let count = |sizes: &[usize]| {
            let product = sizes
                .iter()
                .try_fold(1usize, |n, &size| n.checked_mul(size))?;
            i32::try_from(product).ok().map(|product| product as u32)
        };
        let pair = |(h, w): (usize, usize)| Some([count(&[h])? as i32, count(&[w])? as i32]);
        let [batch, ci, h, w] = geometry.input_dims();
        let [co, _, kh, kw] = geometry.weight_dims();
        let [_, _, oh, ow] = geometry.output_dims();
        let (step, tap, pad) = (
            pair(params.stride)?,
            pair(params.dilation)?,
            pair(params.padding)?,
        );
        // The padded image bounds every coordinate the kernels add up, and the
        // span of an operand every distance.
        pair((
            h.checked_add(2 * params.padding.0)?,
            w.checked_add(2 * params.padding.1)?,
        ))?;
        for layout in [lhs, rhs] {
            let mut axes = layout.dims().iter().zip(layout.strides());
            axes.try_fold(0u32, |span, (&dim, &stride)| {
                span.checked_add(count(&[dim, stride])?)
            })?;
        }
        let [kernel, input, output] = [pair((kh, kw))?, pair((h, w))?, pair((oh, ow))?];
        let unsigned = |grid: [i32; 2]| grid.map(|size| size as u32);
        let common = ConvProduct {
            lhs_offset: lhs.offset() as u64,
            rhs_offset: rhs.offset() as u64,
            rhs_y: rhs.strides()[2] as u32,
            rhs_x: rhs.strides()[3] as u32,
            origin: pad.map(|pad| -pad),
            size: input,
            divisor: [1, 1],
            ..ConvProduct::default()
        };
        let (l, r) = (lhs.strides(), rhs.strides());
        Some(match op {
            ConvOp::Conv2dInputGrad => ConvProduct {
                lhs_row: l[1] as u32,
                lhs_outer: l[0] as u32,
                rhs_batch: r[0] as u64,
                rhs_depth: r[1] as u32,
                m: count(&[ci])?,
                k: count(&[co, kh, kw])?,
                n: count(&[h, w])?,
                depth_grid: unsigned(kernel),
                col_grid: unsigned(input),
                // `source = out * step + tap * dilation - pad`, solved for `out`.
                depth_step: tap.map(|tap| -tap),
                col_step: [1, 1],
                origin: pad,
                size: output,
                divisor: step,
                ..common
            },
            ConvOp::Conv2dWeightGrad => ConvProduct {
                lhs_row: l[1] as u32,
                lhs_outer: l[0] as u32,
                rhs_depth: r[0] as u32,
                rhs_col: r[1] as u32,
                m: count(&[co])?,
                k: count(&[batch, oh, ow])?,
                n: count(&[ci, kh, kw])?,
                depth_grid: unsigned(output),
                col_grid: unsigned(kernel),
                depth_step: step,
                col_step: tap,
                ..common
            },
            _ => ConvProduct {
                lhs_row: l[0] as u32,
                lhs_outer: l[1] as u32,
                rhs_batch: r[0] as u64,
                rhs_depth: r[1] as u32,
                m: count(&[co])?,
                k: count(&[ci, kh, kw])?,
                n: count(&[oh, ow])?,
                depth_grid: unsigned(kernel),
                col_grid: unsigned(output),
                depth_step: tap,
                col_step: step,
                ..common
            },
        })
    }
}
