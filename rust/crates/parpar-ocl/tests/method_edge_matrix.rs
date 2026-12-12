use parpar_backend::composite::RangeBackend;
use parpar_gf16::gf;
use parpar_ocl::{enumerate, host::OclBackend};

fn bytes(seed: u32, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_add(0x9e3779b9);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as u8
        })
        .collect()
}

#[test]
fn ocl_method_edge_matrix_matches_scalar() {
    let plats = enumerate();
    if plats.is_empty() || plats.iter().all(|p| p.devices.is_empty()) {
        eprintln!("no OpenCL device - skipping");
        return;
    }
    let (pi, di) = plats
        .iter()
        .enumerate()
        .find_map(|(pi, p)| (!p.devices.is_empty()).then_some((pi as i32, 0i32)))
        .unwrap();
    let methods = [1, 2, 3, 4, 5, 6, 14];
    let cases = [
        (2usize, 1usize, &[1usize][..], &[2usize][..]),
        (4, 3, &[1, 2, 4], &[4, 3, 1]),
        (62, 5, &[1, 3, 8], &[62, 17, 61]),
        (64, 4, &[1, 2, 8, 9], &[64, 63, 1]),
        (66, 3, &[1, 5, 9], &[66, 65, 2]),
        (1000, 6, &[1, 4, 8, 16], &[1000, 999, 12, 3]),
        (4096, 5, &[1, 3, 8, 16], &[4096, 4095, 17, 1]),
    ];
    let mut checked = 0usize;
    let mut skipped = 0usize;
    for &method in &methods {
        for &(slice, nouts, input_counts, lengths) in &cases {
            let mut be = match OclBackend::new(pi, di, 2) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("method {method}: backend unavailable: {e}");
                    skipped += 1;
                    continue;
                }
            };
            be.set_slice_size(slice);
            if let Err(e) = be.init(method, 0, 0, 0, 0, 32) {
                eprintln!("method {method}: init unavailable: {e}");
                skipped += 1;
                continue;
            }
            let exps: Vec<u16> = (0..nouts as u16)
                .map(|i| i.wrapping_mul(7).wrapping_add(1))
                .collect();
            be.set_recovery_slices(Some(&exps), nouts).unwrap();
            let mut inputs = Vec::new();
            for (k, &count) in input_counts.iter().enumerate() {
                for n in 0..count {
                    let len = lengths[(n + k) % lengths.len()].min(slice);
                    inputs.push(bytes(
                        (method as u32) * 65536 + (k as u32) * 257 + n as u32,
                        len,
                    ));
                }
            }
            for (i, data) in inputs.iter().enumerate() {
                loop {
                    match be.can_add() {
                        parpar_backend::composite::CanAdd::Full => {
                            std::thread::sleep(std::time::Duration::from_millis(1))
                        }
                        _ => break,
                    }
                }
                be.add_input(data, i as u16, false)
                    .unwrap_or_else(|e| panic!("method {method} slice {slice} add {i}: {e}"));
            }
            be.end_input().unwrap();
            for (oi, &e) in exps.iter().enumerate() {
                let mut acc = vec![0u8; slice];
                for (i, data) in inputs.iter().enumerate() {
                    let mut padded = vec![0u8; slice];
                    padded[..data.len()].copy_from_slice(data);
                    let coeff = gf::gfmat_coeff(i as u16, e);
                    gf::muladd_region(&mut acc, &padded, slice, coeff);
                }
                let mut got = vec![0u8; slice];
                let valid = be.get_output(oi, &mut got).unwrap();
                assert!(
                    valid,
                    "method {method} slice {slice} output {oi}: checksum invalid"
                );
                assert_eq!(
                    got, acc,
                    "method {method} slice {slice} output {oi} mismatch"
                );
            }
            checked += 1;
        }
    }
    eprintln!("ocl edge matrix: checked={checked} skipped={skipped}");
    assert!(checked > 0);
}
