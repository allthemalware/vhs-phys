//! Shared IEEE-754 f64 math WGSL prelude and verification tests.

/// WGSL `f64` transcendental math prelude concatenated ahead of optional-`f64` kernels.
pub(crate) const MATH_F64_WGSL: &str = include_str!("shaders/math_f64.wgsl");

/// Prepends the `math_f64` WGSL definitions onto `kernel_src`.
pub(crate) fn with_math_f64(kernel_src: &str) -> String {
    let mut out = String::with_capacity(MATH_F64_WGSL.len() + kernel_src.len() + 1);
    out.push_str(MATH_F64_WGSL);
    out.push('\n');
    out.push_str(kernel_src);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Gpu;

    // Evaluation test shader: op 0=exp, 1=exp2, 2=expm1, 3=log, 4=log1p, 5=sin, 6=cos, 7=sin_2pi, 8=cos_2pi, 9=pow(x, 0.45), 10=sqrt, 11=atan, 12=atan2(x, -0.37), 13=atan2(-0.37, x), 14=atan2(x, 0.0), 15=atan2(0.0, x)
    const TEST_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> inputs: array<f64>;
@group(0) @binding(1) var<storage, read_write> outputs: array<f64>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let stride = 16u;
    let total = arrayLength(&outputs);
    if idx >= total {
        return;
    }
    let case_idx = idx / stride;
    let op = idx % stride;
    let x = inputs[case_idx];
    var res = 0.0lf;
    switch op {
        case 0u: { res = exp_f64(x); }
        case 1u: { res = exp2_f64(x); }
        case 2u: { res = expm1_f64(x); }
        case 3u: { res = log_f64(x); }
        case 4u: { res = log1p_f64(x); }
        case 5u: { res = sin_f64(x); }
        case 6u: { res = cos_f64(x); }
        case 7u: { res = sin_2pi_f64(x); }
        case 8u: { res = cos_2pi_f64(x); }
        case 9u: { res = pow_f64(x, 0.45lf); }
        case 10u: { res = sqrt(max(x, 0.0lf)); }
        case 11u: { res = atan_f64(x); }
        case 12u: { res = atan2_f64(x, -0.37lf); }
        case 13u: { res = atan2_f64(-0.37lf, x); }
        case 14u: { res = atan2_f64(x, 0.0lf); }
        default: { res = atan2_f64(0.0lf, x); }
    }
    outputs[idx] = res;
}
"#;

    #[test]
    fn gpu_context_modes_work() {
        let Ok(gpu_default) = Gpu::new() else {
            return;
        };
        let gpu_portable = Gpu::new_portable().expect("portable GPU context failed");
        assert!(
            !gpu_portable.has_shader_f64(),
            "new_portable() must disable SHADER_F64"
        );
        eprintln!(
            "adapter='{}' default_f64={} portable_f64={}",
            gpu_default.adapter_info().name,
            gpu_default.has_shader_f64(),
            gpu_portable.has_shader_f64(),
        );
    }

    #[test]
    fn math_f64_matches_host_f64() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        if !gpu.has_shader_f64() {
            return;
        }

        let cases: Vec<f64> = vec![
            0.0,
            -0.0,
            1e-16,
            -1e-16,
            1e-10,
            -1e-10,
            1e-4,
            -1e-4,
            0.125,
            -0.125,
            0.25,
            -0.25,
            0.5,
            -0.5,
            1.0,
            -1.0,
            1.25,
            -1.25,
            std::f64::consts::PI,
            -std::f64::consts::PI,
            std::f64::consts::TAU,
            10.0,
            -10.0,
            50.0,
            -50.0,
            250.0,
            -250.0,
            700.0,
            -700.0,
            -740.0, // subnormal exp regime
            1e-312, // subnormal log regime
            2.0_f64.powi(-512),
            2.0_f64.powi(-768),
            2.0_f64.powi(512),
            12345.678901234567,
            -12345.678901234567,
            1_000_000.0 * std::f64::consts::PI + 1e-7,
            1_000_000.0 + 0.125,
        ];

        let stride = 16usize;
        let out_len = cases.len() * stride;
        let in_buf = gpu.upload_f64(&cases, "math_f64_in");
        let out_buf = gpu.storage_f64(out_len, "math_f64_out");

        let shader_src = with_math_f64(TEST_SHADER);
        let module = gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("math_f64_test"),
                source: wgpu::ShaderSource::Wgsl(shader_src.into()),
            });
        let bgl = gpu
            .device()
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("math_f64_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pl = gpu
            .device()
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("math_f64_pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let pipeline = gpu
            .device()
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("math_f64_pipe"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let bg = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("math_f64_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("math_f64_enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(out_len.div_ceil(64) as u32, 1, 1);
        }
        gpu.queue().submit(Some(enc.finish()));
        let got = gpu.download_f64(&out_buf, out_len);

        let op_names = [
            "exp",
            "exp2",
            "expm1",
            "log",
            "log1p",
            "sin",
            "cos",
            "sin_2pi",
            "cos_2pi",
            "pow",
            "sqrt",
            "atan",
            "atan2_y_neg",
            "atan2_neg_x",
            "atan2_y_0",
            "atan2_0_x",
        ];

        for (ci, &x) in cases.iter().enumerate() {
            let base = ci * stride;
            let expected = [
                if x <= -745.1332191019412 {
                    0.0
                } else {
                    x.exp().min(f64::MAX)
                },
                x.exp2().min(f64::MAX),
                x.exp_m1().min(f64::MAX),
                if x > 0.0 { x.ln() } else { -f64::MAX },
                if x > -1.0 { x.ln_1p() } else { -f64::MAX },
                x.sin(),
                x.cos(),
                (std::f64::consts::TAU * (x - x.floor())).sin(),
                (std::f64::consts::TAU * (x - x.floor())).cos(),
                if x <= 0.0 { 0.0 } else { x.powf(0.45) },
                x.max(0.0).sqrt(),
                x.atan(),
                x.atan2(-0.37),
                (-0.37_f64).atan2(x),
                x.atan2(0.0),
                0.0_f64.atan2(x),
            ];
            for op in 0..stride {
                let g = got[base + op];
                let e = expected[op];
                if e == 0.0 && g == 0.0 {
                    continue;
                }
                if e.abs() == f64::MAX || !e.is_finite() {
                    continue;
                }
                if (op == 5 || op == 6 || op == 7 || op == 8) && x.abs() > 1.0e8 {
                    assert!(g.is_finite() && g.abs() <= 1.0 + 1e-12);
                    continue;
                }
                let abs_err = (g - e).abs();
                let rel_err = abs_err / e.abs().max(1e-300);
                if e.abs() >= 1e-305 {
                    assert!(
                        rel_err <= 1e-14 || abs_err <= 1e-15,
                        "mismatch op={} x={:e}: got={:.17e} exp={:.17e} rel={:e} abs={:e}",
                        op_names[op],
                        x,
                        g,
                        e,
                        rel_err,
                        abs_err
                    );
                } else {
                    // Subnormal regime near 2^-1074
                    assert!(
                        rel_err <= 1e-12 || abs_err <= 1e-320,
                        "subnormal mismatch op={} x={:e}: got={:.17e} exp={:.17e}",
                        op_names[op],
                        x,
                        g,
                        e
                    );
                }
            }
        }
    }
}
