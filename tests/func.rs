//! The `func` transforms: values, shapes, nesting, what they keep traced, and
//! errors.

use rstorch::func;
use rstorch::prelude::*;

const CPU: Device = Device::Cpu;

fn t(values: &[f64], shape: impl Into<Shape>) -> Tensor {
    Tensor::from_vec(values.to_vec(), shape, &CPU).unwrap()
}

fn v(t: &Tensor) -> Vec<f64> {
    t.to_vec::<f64>().unwrap()
}

fn is_traced(t: &Tensor) -> bool {
    !matches!(t.backward(), Err(Error::NotTraced { .. }))
}

#[test]
fn products_agree_with_the_jacobian() -> Result<()> {
    // Two inputs, three outputs, nothing symmetric.
    let f = |x: &Tensor| {
        let (a, b) = (x.narrow(0, 0, 1)?, x.narrow(0, 1, 1)?);
        Tensor::cat(&[&a.mul(&b)?, &a.exp()?, &b.pow(3.0)?], 0)
    };
    let x = t(&[0.5, 2.0], [2]);
    let e = 0.5f64.exp();
    let jacobian = func::jacobian(f, &x)?;
    assert_eq!(jacobian.dims(), &[3, 2]);
    assert_eq!(v(&jacobian), vec![2.0, 0.5, e, 0.0, 0.0, 12.0]);

    let (y, product) = func::vjp(f, &x, &t(&[1.0, 2.0, 3.0], [3]))?;
    assert_eq!(v(&y), vec![1.0, e, 8.0]);
    assert_eq!(v(&product), vec![2.0 + 2.0 * e, 36.5]);
    let (y, product) = func::jvp(f, &x, &t(&[1.0, 10.0], [2]))?;
    assert_eq!(v(&y), vec![1.0, e, 8.0]);
    assert_eq!(v(&product), vec![7.0, e, 120.0]);
    assert!(!is_traced(&jacobian) && !is_traced(&y) && !is_traced(&product));
    Ok(())
}

#[test]
fn nesting_keeps_the_variables_apart() -> Result<()> {
    let one = t(&[1.0], [1]);
    // d/dx [x · d/dy (x + y)] = 1: the inner derivative is not in x.
    let outer = func::grad(|x| x.mul(&func::grad(|y| x.add(y), &one)?), &one)?;
    assert_eq!(v(&outer), vec![1.0]);
    // d/dx [∂/∂y (x·y²) at y = x] = d/dx 2x² = 4x, not 6x.
    let x = t(&[3.0], [1]);
    let outer = func::grad(|x| func::grad(|y| x.mul(y)?.mul(y), x), &x)?;
    assert_eq!(v(&outer), vec![12.0]);
    // Third order, through a Hessian: d/dx (x⁴)″ = 24x.
    let third = func::grad(|x| func::hessian(|x| x.pow(4.0), x)?.sum_all(), &x)?;
    assert_eq!(v(&third), vec![72.0]);
    // A product is linear in its vector: d/dv vᵀJ·1 = J·1.
    let through_v = func::grad(|v| func::vjp(|x| x.pow(2.0), &x, v)?.1.sum_all(), &one)?;
    assert_eq!(v(&through_v), vec![6.0]);
    let through_v = func::grad(|v| func::hvp(|x| x.pow(3.0), &x, v), &one)?;
    assert_eq!(v(&through_v), vec![18.0]);
    Ok(())
}

#[test]
fn a_result_is_traced_only_through_what_the_closure_used() -> Result<()> {
    let x = t(&[2.0], [1]);
    let mut w = Param::new(t(&[5.0], [1]));
    let f = |w: Tensor| move |x: &Tensor| x.mul(x)?.mul(&w);

    let slope = func::grad(f(w.get(Mode::TRAIN)), &x)?;
    let grads = slope.backward()?;
    // The input of the transform is not a leaf of the surrounding loss.
    assert_eq!(grads.len(), 1);
    assert_eq!(v(&grads.wrt(&w)?), vec![4.0]);

    w.freeze();
    assert!(!is_traced(&func::grad(f(w.get(Mode::TRAIN)), &x)?));
    Ok(())
}

#[test]
fn a_straight_through_estimator_has_a_first_derivative_in_every_mode() -> Result<()> {
    let round_ste = |x: &Tensor| {
        Tensor::with_gradient("round_ste", &x.detach().round()?, &[x], |_, g| {
            Ok(vec![Some(g.clone())])
        })
    };
    let w = Param::new(t(&[3.0, -1.0], [2]));
    let x = t(&[0.4, 1.6], [2]);
    for mode in [Mode::EVAL, Mode::TRAIN] {
        let f = |x: &Tensor| round_ste(x)?.mul(&w.get(mode))?.sum_all();
        assert_eq!(v(&func::grad(f, &x)?), vec![3.0, -1.0]);
        assert_eq!(v(&func::jacobian(f, &x)?), vec![3.0, -1.0]);
        // How the slope depends on w went through the rule.
        let hidden = func::grad(f, &x)?.sum_all()?.backward();
        match mode.records() {
            true => assert!(matches!(
                hidden,
                Err(Error::NotDifferentiable {
                    op: "round_ste",
                    ..
                })
            )),
            false => assert!(matches!(hidden, Err(Error::NotTraced { .. }))),
        }
        assert!(matches!(
            func::hvp(|x| round_ste(x)?.pow(2.0)?.sum_all(), &x, &x),
            Err(Error::NotDifferentiable {
                op: "round_ste",
                ..
            })
        ));
    }
    Ok(())
}

#[test]
fn a_first_order_rule_cannot_hide_behind_a_special_cotangent() -> Result<()> {
    // Says "no gradient" when the cotangent happens to be zero.
    fn identity(x: &Tensor) -> Result<Tensor> {
        Tensor::with_gradient("sparse", x, &[x], |_, g| {
            let zero = g.abs()?.sum_all()?.item()? == 0.0;
            Ok(vec![(!zero).then(|| g.clone())])
        })
    }
    type Function = fn(&Tensor) -> Result<Tensor>;
    // Beside a term that has a second derivative, whether or not the rule sees
    // a zero cotangent on the way there.
    let mixed: Function = |x| identity(&x.mul(x)?)?.add(x);
    let dead: Function = |x| identity(&x.mul(x)?)?.mul(&x.sub(x)?)?.add(&x.pow(3.0)?);
    let two = t(&[2.0], [1]);
    let blocked = |result: Result<Tensor>| {
        assert!(matches!(
            result,
            Err(Error::NotDifferentiable { op: "sparse", .. })
        ));
    };
    assert_eq!(v(&func::vjp(identity, &two, &two)?.1), vec![2.0]);
    blocked(func::jvp(identity, &two, &two).map(|(_, product)| product));
    for f in [mixed, dead] {
        blocked(func::jvp(f, &two, &two).map(|(_, product)| product));
        blocked(func::hvp(f, &two, &two));
        blocked(func::hessian(f, &two));
    }
    Ok(())
}

#[test]
fn a_derivative_that_lost_its_last_dependency_is_untraced() -> Result<()> {
    let x = t(&[3.0], [1]);
    let w = Param::new(t(&[5.0], [1]));
    let shifted = |x: &Tensor| x.pow(2.0)?.add(&w.get(Mode::TRAIN));

    // The slope 2x does not involve w, although the output did.
    let slope = func::grad(shifted, &x)?;
    assert_eq!(v(&slope), vec![6.0]);
    assert!(!is_traced(&slope) && slope.traced().is_ok());
    assert!(func::hessian(shifted, &x)?.traced().is_ok());
    let (y, product) = func::jvp(shifted, &x, &x)?;
    assert!(is_traced(&y) && product.traced().is_ok());

    // Nor does it count that an inner transform left its own argument behind.
    let nested = func::grad(|x| func::grad(shifted, x)?.mul(&w.get(Mode::TRAIN)), &x)?;
    assert_eq!(v(&nested), vec![10.0]);
    assert_eq!(v(&nested.backward()?.wrt(&w)?), vec![2.0]);
    let nested = func::grad(
        |x| {
            let inner = func::grad(|z| z.mul(z)?.mul(&w.get(Mode::TRAIN)), &t(&[1.0], [1]))?;
            x.pow(2.0)?.add(&inner)
        },
        &x,
    )?;
    assert!(nested.traced().is_ok());

    // An enclosing transform is a real dependency for as long as it runs.
    let second = func::grad(|x| func::grad(shifted, x), &x)?;
    assert_eq!(v(&second), vec![2.0]);
    Ok(())
}

#[test]
fn what_does_not_depend_on_the_input_has_a_zero_derivative() -> Result<()> {
    let x = t(&[1.0, 2.0], [2]);
    let constant = t(&[3.0], [1]);
    assert_eq!(v(&func::grad(|_| Ok(constant.clone()), &x)?), vec![0.0; 2]);
    assert_eq!(
        v(&func::jacobian(|_| Ok(constant.clone()), &x)?),
        vec![0.0; 2]
    );
    // Linear: a first derivative, and no second.
    assert_eq!(v(&func::hvp(|x| x.sum_all(), &x, &x)?), vec![0.0; 2]);
    assert_eq!(v(&func::hessian(|x| x.sum_all(), &x)?), vec![0.0; 4]);
    let (y, product) = func::jvp(|_| Ok(constant.clone()), &x, &x)?;
    assert_eq!((v(&y), v(&product)), (vec![3.0], vec![0.0]));
    // The identity is its own output.
    assert_eq!(
        v(&func::jacobian(|x| Ok(x.clone()), &x)?),
        vec![1.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(func::jacobian(|x| x.narrow(0, 0, 0), &x)?.dims(), &[0, 2]);
    Ok(())
}

#[test]
fn misuse_is_reported_by_the_function_that_was_called() {
    let x = t(&[1.0, 2.0], [2]);
    let short = t(&[1.0], [1]);
    let square = |x: &Tensor| x.mul(x);
    assert!(matches!(
        func::grad(square, &x),
        Err(Error::InvalidArg {
            op: "func::grad",
            ..
        })
    ));
    assert!(matches!(
        func::hvp(square, &x, &x),
        Err(Error::InvalidArg {
            op: "func::hvp",
            ..
        })
    ));
    assert!(matches!(
        func::vjp(square, &x, &short),
        Err(Error::ShapeMismatch {
            op: "func::vjp",
            ..
        })
    ));
    assert!(matches!(
        func::jvp(square, &x, &x.to_dtype(DType::F32).unwrap()),
        Err(Error::DTypeMismatch {
            op: "func::jvp",
            ..
        })
    ));
    let ints = Tensor::from_vec(vec![1i64], [1], &CPU).unwrap();
    assert!(matches!(
        func::jacobian(square, &ints),
        Err(Error::InvalidArg {
            op: "func::jacobian",
            ..
        })
    ));
    assert!(matches!(
        func::jacobian(|x| x.gt(&short), &x),
        Err(Error::InvalidArg {
            op: "func::jacobian",
            ..
        })
    ));
    // The closure's own error comes through.
    assert!(matches!(
        func::grad(|x| x.reshape([3]), &x),
        Err(Error::ReshapeMismatch { op: "reshape", .. })
    ));
}
