//! Guards the real-time contract: zero heap allocations per control step, bounded latency, saturated outputs and strict loading.
mod common;
use qortex_rs::{Controller, MlpPolicy, StudentController};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

struct Counting;
thread_local!(static ALLOCS: Cell<usize> = const { Cell::new(0) });
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.with(|a| a.set(a.get() + 1));
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}
#[global_allocator]
static A: Counting = Counting;

#[test]
fn control_step_never_allocates() {
    let mut c = StudentController::<3>::load(common::fixture("arm.json")).unwrap();
    let before = ALLOCS.with(|a| a.get());
    for i in 0..1000 {
        std::hint::black_box(c.step(&[i as f64 * 1e-3; 3], &[0.1; 3], &[0.2; 3], 0.01));
    }
    assert_eq!(ALLOCS.with(|a| a.get()) - before, 0);
}

#[test]
fn latency_under_budget() {
    // Budget: 2 ms period at 500 Hz; demand 20 us median in release, 200 us in unoptimised debug builds.
    let budget_ns = if cfg!(debug_assertions) { 200_000 } else { 20_000 };
    let mut c = StudentController::<3>::load(common::fixture("arm.json")).unwrap();
    let mut ns: Vec<u128> = (0..5000)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(c.step(&[0.3; 3], &[0.0; 3], &[0.0; 3], 0.01));
            t.elapsed().as_nanos()
        })
        .collect();
    ns.sort_unstable();
    assert!(ns[ns.len() / 2] < budget_ns, "median {} ns", ns[ns.len() / 2]);
}

#[test]
fn outputs_saturate_at_torque_limits() {
    let mut c = StudentController::<3>::load(common::fixture("arm.json")).unwrap();
    let u = c.step(&[0.0; 3], &[0.0; 3], &[50.0; 3], 0.01);
    for (ui, lim) in u.iter().zip([15.0, 10.0, 5.0]) {
        assert!(ui.abs() <= lim + 1e-12 && ui.is_finite(), "{u:?}");
    }
}

#[test]
fn rejects_wrong_joint_count_and_corrupt_files() {
    assert!(StudentController::<2>::load(common::fixture("arm.json")).is_err());
    let text = std::fs::read_to_string(common::fixture("arm.json")).unwrap();
    assert!(MlpPolicy::from_json(&text.replacen("\"inputs\": 6", "\"inputs\": 7", 1)).is_err());
    assert!(MlpPolicy::from_json(&text.replace("tanh", "relu")).is_err());
    assert!(MlpPolicy::from_json("{").is_err());
}
