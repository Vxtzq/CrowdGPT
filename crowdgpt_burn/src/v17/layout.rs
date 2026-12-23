//! Order of CrowdV17.core_named_parameters(). The table is a separate file.
use crate::model::ModelConfig;

pub(super) fn tensors(c: ModelConfig, ed: usize) -> Vec<(String, usize)> {
    let (d, heads, h) = (c.dim, c.n_heads, c.head_dim);
    let mut out = vec![("embed_tokens.weight".to_owned(), c.vocab_size * d)];
    for (group, count) in [("entry", 6), ("core", 8), ("exit", 6)] {
        for i in 0..count {
            let mut add = |name: &str, n| out.push((format!("{group}_blocks.{i}.{name}"), n));
            let gdn = group == "core" && (i + 1) % 4 != 0;
            if group == "core" {
                add("loop_film_attn", 3 * d);
                add("loop_film_mlp", 3 * d);
            }
            if !gdn && !(group == "entry" && i == 0) {
                add("v_res_alpha", 1);
            }
            add("norm1.weight", d);
            add("norm2.weight", d);
            if gdn {
                for p in ["q", "k", "v", "g"] {
                    add(&format!("deltanet.{p}_proj.weight"), heads * h * d);
                }
                for p in ["alpha", "beta"] {
                    add(&format!("deltanet.{p}_proj.weight"), heads * d);
                    add(&format!("deltanet.{p}_proj.bias"), heads);
                }
                add("deltanet.o_norm.weight", h);
                add("deltanet.proj.weight", d * heads * h);
            } else {
                add("q_proj.weight", heads * h * d);
                add("k_proj.weight", c.n_kv_heads * h * d);
                add("v_proj.weight", c.n_kv_heads * h * d);
                add("o_proj.weight", d * heads * h);
                add("q_norm.weight", h);
                add("k_norm.weight", h);
            }
            for p in ["gate", "up", "down"] {
                add(&format!("{p}_proj.weight"), c.mlp_hidden * d);
            }
        }
    }
    for (name, n) in [
        ("loop_cond.loop_emb", 3 * d),
        ("loop_cond.loop_alpha", 3),
        ("loop_cond.loop_norm.weight", d),
        ("norm.weight", d),
        ("mtp_head.norm_h.weight", d),
        ("mtp_head.norm_e.weight", d),
        ("mtp_head.proj.weight", 2 * d * d),
        ("mtp_head.out_norm.weight", d),
        ("engram.gate", 1),
        ("engram.norm.weight", ed),
        ("engram.proj.weight", ed * d),
    ] {
        out.push((name.to_owned(), n));
    }
    out
}

#[test]
fn production_layout_matches_spk3() {
    let lengths: Vec<_> = tensors(ModelConfig::V17, super::ENGRAM_DIM)
        .iter()
        .map(|(_, n)| *n)
        .collect();
    assert!(crate::spk3::Writer::new(&lengths).is_ok());
    assert_eq!(ModelConfig::V17.engram_numel(), 349_999_616);
}
