//! Proves the rollout and scoring hot paths never call the allocator, by counting this thread's allocations with a wrapping global allocator.
use qortex_wm::{Scratch, WorldModel};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local!(static ALLOCS: Cell<usize> = const { Cell::new(0) });

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get() + 1));
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn hot_path_is_allocation_free() {
    let m = WorldModel::from_bytes(include_bytes!("../fixtures/parity.qwm")).unwrap();
    let (h, n) = (15, 64);
    let mut s = Scratch::new(&m);
    let z0 = vec![0.2; m.z_dim];
    let seqs = vec![0.3; n * h * m.a_dim];
    let (mut zs, mut rs, mut ret) = (vec![0.0; h * m.z_dim], vec![0.0; h], vec![0.0; n]);
    let before = ALLOCS.with(Cell::get);
    m.rollout(&mut s, &z0, &seqs[..h * m.a_dim], &mut zs, &mut rs);
    m.score(&mut s, &z0, h, &seqs, &mut ret);
    assert_eq!(ALLOCS.with(Cell::get), before, "hot path allocated");
    assert!(ret.iter().all(|r| r.is_finite()));
}
