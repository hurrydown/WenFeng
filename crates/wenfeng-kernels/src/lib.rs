//! `wenfeng-kernels`: Lightweight Production CUDA (`sm_121a`) FFI for 40-Layer Resident TP4/SP4 Engine & 32-Layer Vision ViT.

#[cfg(target_os = "linux")]
extern "C" {
    // Full 40-Layer Resident Batched Engine (`wenfeng_resident_fwd.cu`)
    pub fn nr_engine_create(rank: i32, turbo_mode: i32, max_slots: i32, max_kv_pages: i32) -> *mut std::ffi::c_void;
    pub fn nr_engine_load_globals(
        handle: *mut std::ffi::c_void,
        h_embed: *const u8,
        h_norm: *const u8,
        h_head_bf16: *const u8,
        h_cert_wi8: *const i8,
        h_cert_sc: *const f32,
        h_cert_bd: *const f32,
    ) -> i32;
    pub fn nr_engine_load_layer_dense(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        h_attn_norm: *const u8,
        h_ffn_norm: *const u8,
        h_q_norm: *const u8,
        h_kv_norm: *const u8,
        h_hc_attn_fn: *const f32,
        h_hc_attn_sc: *const f32,
        h_hc_attn_bs: *const f32,
        h_hc_ffn_fn: *const f32,
        h_hc_ffn_sc: *const f32,
        h_hc_ffn_bs: *const f32,
        h_attn_sink: *const f32,
        h_wqa: *const u8,
        h_wqa_s: *const u8,
        h_wkv: *const u8,
        h_wkv_s: *const u8,
        h_wqb_loc: *const u8,
        h_wqb_loc_s: *const u8,
        h_woa_loc: *const u8,
        h_woa_loc_s: *const u8,
        h_wob_loc: *const u8,
        h_wob_loc_s: *const u8,
        h_gate_w: *const u8,
        h_gate_bias: *const f32,
        h_sh_w1: *const u8,
        h_sh_s1: *const u8,
        h_sh_w3: *const u8,
        h_sh_s3: *const u8,
        h_sh_w2: *const u8,
        h_sh_s2: *const u8,
        h_eng_wkv: *const u8,
        h_eng_wkv_s: *const u8,
        h_eng_qw: *const u8,
        h_eng_kw: *const u8,
        h_comp_wkv: *const u8,
        h_comp_wgate: *const u8,
        h_comp_norm: *const u8,
        h_idx_wk: *const u8,
        h_idx_knorm: *const u8,
        h_idx_wqb: *const u8,
        h_idx_wqb_s: *const u8,
        h_idx_wproj: *const u8,
    ) -> i32;
    pub fn nr_engine_load_layer_experts(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        w1_384: *const u8,
        s1_384: *const u8,
        w3_384: *const u8,
        s3_384: *const u8,
        w2_384: *const u8,
        s2_384: *const u8,
    ) -> i32;
    pub fn nr_engine_set_page_table(
        handle: *mut std::ffi::c_void,
        slot: i32,
        src_idx: i32,
        pages: *const i32,
        n_pages: i32,
    ) -> i32;
    pub fn nr_engine_swa_snap_save(handle: *mut std::ffi::c_void, slot: i32, snap_id: i32) -> i32;
    pub fn nr_engine_swa_snap_load(handle: *mut std::ffi::c_void, slot: i32, snap_id: i32) -> i32;
    pub fn nr_engine_copy_kv_pages(
        handle: *mut std::ffi::c_void,
        h_dst_pages: *const i32,
        h_src_pages: *const i32,
        n_pages: i32,
    ) -> i32;
    pub fn nr_engine_embed_batch(
        handle: *mut std::ffi::c_void,
        h_tok_ids: *const i32,
        h_slots: *const i32,
        h_pos: *const i32,
        m: i32,
    ) -> i32;
    pub fn nr_engine_engram_batch(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        h_eng_bf16_batch: *const u16,
        m: i32,
    ) -> i32;
    pub fn nr_engine_engram_sharded_proj(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        h_eng_bf16_batch: *const u16,
        m: i32,
    ) -> i32;
    pub fn nr_engine_engram_gate_add_4slot(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m: i32,
    ) -> i32;
    pub fn nr_engine_register_rdma_slab(
        handle: *mut std::ffi::c_void,
        h_ptr: *mut std::ffi::c_void,
        bytes: usize,
    ) -> i32;
    pub fn nr_engine_layer_attn_batch(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        h_slots: *const i32,
        h_pos: *const i32,
        m: i32,
        h_attn_partial: *mut std::ffi::c_void,
        use_bf16: i32,
    ) -> i32;
    pub fn nr_engine_layer_ffn_batch(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        h_attn_reduced: *const std::ffi::c_void,
        m: i32,
        h_ffn_partial: *mut std::ffi::c_void,
        use_bf16: i32,
    ) -> i32;
    pub fn nr_engine_layer_ffn_post_batch(
        handle: *mut std::ffi::c_void,
        h_ffn_reduced: *const std::ffi::c_void,
        m: i32,
        use_bf16: i32,
    ) -> i32;
    pub fn nr_engine_lm_head_batch(
        handle: *mut std::ffi::c_void,
        m: i32,
        last_only: i32,
        h_out_top1_ids: *mut i32,
        h_out_top1_logits: *mut f32,
    ) -> i32;
    pub fn nr_engine_lm_head_gather_batch(
        handle: *mut std::ffi::c_void,
        h_row_idx: *const i32,
        out_m: i32,
        h_out_top1_ids: *mut i32,
        h_out_top1_logits: *mut f32,
    ) -> i32;
    pub fn nr_engine_lm_head_top64_batch(
        handle: *mut std::ffi::c_void,
        m: i32,
        last_only: i32,
        h_out_ids_64: *mut i32,
        h_out_logits_64: *mut f32,
    ) -> i32;
    pub fn nr_engine_lm_head_top64_gather_batch(
        handle: *mut std::ffi::c_void,
        h_row_idx: *const i32,
        out_m: i32,
        h_out_ids_64: *mut i32,
        h_out_logits_64: *mut f32,
    ) -> i32;
    pub fn nr_engine_lm_head_gumbel_batch(
        handle: *mut std::ffi::c_void,
        m: i32,
        last_only: i32,
        h_inv_temps: *const f32,
        h_seeds: *const u64,
        h_out_top1_ids: *mut i32,
        h_out_top1_scores: *mut f32,
    ) -> i32;
    pub fn nr_engine_lm_head_gumbel_gather_batch(
        handle: *mut std::ffi::c_void,
        h_row_idx: *const i32,
        out_m: i32,
        h_inv_temps: *const f32,
        h_seeds: *const u64,
        h_out_top1_ids: *mut i32,
        h_out_top1_scores: *mut f32,
    ) -> i32;
    pub fn nr_engine_lm_head_nll_batch(
        handle: *mut std::ffi::c_void,
        m: i32,
        last_only: i32,
        h_targets: *const i32,
        h_out_f64_4: *mut f64,
    ) -> i32;
    pub fn nr_engine_load_dspark_globals(
        handle: *mut std::ffi::c_void,
        h_main_proj_w: *const u8,
        h_main_proj_s: *const u8,
        h_main_norm: *const u8,
        h_final_norm: *const u8,
        h_mk_embed: *const u8,
        h_mk_head_loc: *const u8,
    ) -> i32;
    pub fn nr_engine_load_dspark_hot_vocab(
        handle: *mut std::ffi::c_void,
        hot_base_local: i32,
        hot_v_local: i32,
        h_head_bf16: *const u8,
        h_mk_head_bf16: *const u8,
    ) -> i32;
    pub fn nr_engine_load_dspark_layer(
        handle: *mut std::ffi::c_void,
        mtp_idx: i32,
        h_attn_norm: *const u8,
        h_ffn_norm: *const u8,
        h_q_norm: *const u8,
        h_kv_norm: *const u8,
        h_hc_attn_fn: *const f32,
        h_hc_attn_sc: *const f32,
        h_hc_attn_bs: *const f32,
        h_hc_ffn_fn: *const f32,
        h_hc_ffn_sc: *const f32,
        h_hc_ffn_bs: *const f32,
        h_attn_sink: *const f32,
        h_wqa: *const u8,
        h_wqa_s: *const u8,
        h_wkv: *const u8,
        h_wkv_s: *const u8,
        h_wqb_loc: *const u8,
        h_wqb_loc_s: *const u8,
        h_woa_loc: *const u8,
        h_woa_loc_s: *const u8,
        h_wob_loc: *const u8,
        h_wob_loc_s: *const u8,
        h_gate_w: *const u8,
        h_gate_bias: *const f32,
        h_sh_w1: *const u8,
        h_sh_s1: *const u8,
        h_sh_w3: *const u8,
        h_sh_s3: *const u8,
        h_sh_w2: *const u8,
        h_sh_s2: *const u8,
        w1_128: *const u8,
        s1_128: *const u8,
        w3_128: *const u8,
        s3_128: *const u8,
        w2_128: *const u8,
        s2_128: *const u8,
    ) -> i32;
    pub fn nr_engine_dspark_seed_taps(
        handle: *mut std::ffi::c_void,
        h_slots: *const i32,
        h_pos: *const i32,
        m: i32,
        n_keep: i32,
    ) -> i32;
    pub fn nr_engine_spec_rollback(handle: *mut std::ffi::c_void, slot: i32, base_pos: i32, new_len: i32, verify_len: i32) -> i32;
    pub fn nr_engine_dspark_embed_k(handle: *mut std::ffi::c_void, anchor_tok: i32, anchor_pos: i32, blk: i32) -> i32;
    pub fn nr_engine_dspark_launch_full_k(handle: *mut std::ffi::c_void, slot: i32, anchor_pos: i32, blk: i32) -> i32;
    pub fn nr_engine_dspark_launch_full_chain_k(
        handle: *mut std::ffi::c_void,
        slot: i32,
        win_anchor_pos: i32,
        blk: i32,
        r1_len: i32,
    ) -> i32;
    pub fn nr_engine_set_tree_meta(
        handle: *mut std::ffi::c_void,
        a_end: i32,
        batch_p0: i32,
        h_map_192: *const i8,
        h_parent_12: *const i8,
        h_br_12: *const i8,
    ) -> i32;
    pub fn nr_engine_dspark_markov_step_top2_conf_sampled(
        handle: *mut std::ffi::c_void,
        blk: i32,
        step_j: i32,
        prev_tok: i32,
        inv_temp: f32,
        gumbel_seed: u64,
        h_out_id1: *mut i32,
        h_out_lg1: *mut f32,
        h_out_id2: *mut i32,
        h_out_lg2: *mut f32,
        h_out_conf_prob: *mut f32,
    ) -> i32;
    pub fn nr_engine_tree_commit(
        handle: *mut std::ffi::c_void,
        slot: i32,
        base_pos: i32,
        n_keep: i32,
        a_end: i32,
        h_win_rows: *const i32,
        won_alt_branch: i32,
    ) -> i32;
    pub fn nr_engine_stream_sync(handle: *mut std::ffi::c_void) -> i32;
    pub fn nr_engine_launch_segment_ag4(
        handle: *mut std::ffi::c_void,
        seg_id: i32,
        m: i32,
        is_same_slot: i32,
        spec_active: i32,
        need_idx: i32,
    ) -> i32;
    pub fn nr_engine_dspark_layer_attn_k(
        handle: *mut std::ffi::c_void,
        mtp_idx: i32,
        slot: i32,
        anchor_pos: i32,
        blk: i32,
        h_attn_partial: *mut std::ffi::c_void,
    ) -> i32;
    pub fn nr_engine_dspark_layer_ffn_k(
        handle: *mut std::ffi::c_void,
        mtp_idx: i32,
        blk: i32,
        h_attn_reduced: *const std::ffi::c_void,
        h_ffn_partial: *mut std::ffi::c_void,
    ) -> i32;
    pub fn nr_engine_dspark_base_logits_k(handle: *mut std::ffi::c_void, blk: i32) -> i32;
    pub fn nr_engine_dspark_markov_step_conf_sampled(
        handle: *mut std::ffi::c_void,
        blk: i32,
        step_j: i32,
        prev_tok: i32,
        inv_temp: f32,
        gumbel_seed: u64,
        h_out_local_id: *mut i32,
        h_out_local_logit: *mut f32,
        h_out_conf_prob: *mut f32,
    ) -> i32;
    pub fn nr_engine_spec_snap_save_multi(
        handle: *mut std::ffi::c_void,
        h_slots: *const i32,
        h_base_pos: *const i32,
        h_counts: *const i32,
        b: i32,
    ) -> i32;
    pub fn nr_engine_spec_rollback_multi(
        handle: *mut std::ffi::c_void,
        h_slots: *const i32,
        h_base_pos: *const i32,
        h_new_lens: *const i32,
        h_verify_lens: *const i32,
        b: i32,
    ) -> i32;
    pub fn nr_engine_dspark_seed_taps_multi(
        handle: *mut std::ffi::c_void,
        h_slots: *const i32,
        h_pos: *const i32,
        h_tap_rows: *const i32,
        n_seed: i32,
    ) -> i32;
    pub fn nr_engine_dspark_embed_multi_k(
        handle: *mut std::ffi::c_void,
        h_slots: *const i32,
        h_anchor_toks: *const i32,
        h_anchor_pos: *const i32,
        b: i32,
        blk: i32,
    ) -> i32;
    pub fn nr_engine_dspark_layer_attn_multi_k(
        handle: *mut std::ffi::c_void,
        mtp_idx: i32,
        b: i32,
        blk: i32,
        h_attn_partial: *mut std::ffi::c_void,
    ) -> i32;
    pub fn nr_engine_dspark_layer_ffn_multi_k(
        handle: *mut std::ffi::c_void,
        mtp_idx: i32,
        b: i32,
        blk: i32,
        h_attn_reduced: *const std::ffi::c_void,
        h_ffn_partial: *mut std::ffi::c_void,
    ) -> i32;
    pub fn nr_engine_dspark_base_logits_multi_k(handle: *mut std::ffi::c_void, b: i32, blk: i32) -> i32;
    pub fn nr_engine_dspark_launch_full_multi_k(handle: *mut std::ffi::c_void, b: i32, blk: i32) -> i32;
    pub fn nr_engine_load_dspark_confidence(
        handle: *mut std::ffi::c_void,
        h_conf_wb: *const f32,
        n_floats: i32,
    ) -> i32;
    pub fn nr_engine_dspark_markov_step_multi_conf_sampled_k(
        handle: *mut std::ffi::c_void,
        b: i32,
        blk: i32,
        step_j: i32,
        h_prev_toks: *const i32,
        h_inv_temps: *const f32,
        h_seeds: *const u64,
        h_out_local_ids: *mut i32,
        h_out_local_logits: *mut f32,
        h_out_conf_probs: *mut f32,
    ) -> i32;
    pub fn nr_engine_sp4_suspend_state(handle: *mut std::ffi::c_void, m_full: i32) -> i32;
    pub fn nr_engine_sp4_resume_state(handle: *mut std::ffi::c_void, m_full: i32) -> i32;
    pub fn nr_engine_sp4_export_layer_attn_dense(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        h_wqb_w: *mut u8,
        h_wqb_s: *mut u8,
        h_woa_w: *mut u8,
        h_woa_s: *mut u8,
        h_wob_w: *mut u8,
        h_wob_s: *mut u8,
        h_sh1_w: *mut u8,
        h_sh1_s: *mut u8,
        h_sh3_w: *mut u8,
        h_sh3_s: *mut u8,
        h_sh2_w: *mut u8,
        h_sh2_s: *mut u8,
    ) -> i32;
    pub fn nr_engine_sp4_load_layer_attn_full(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        h_wqb_4x: *const u8,
        h_wqb_s4x: *const u8,
        h_woa_4x: *const u8,
        h_woa_s4x: *const u8,
        h_wob_4x: *const u8,
        h_wob_s4x: *const u8,
        h_sh1_4x: *const u8,
        h_sh1_s4x: *const u8,
        h_sh3_4x: *const u8,
        h_sh3_s4x: *const u8,
        h_sh2_4x: *const u8,
        h_sh2_s4x: *const u8,
    ) -> i32;
    pub fn nr_engine_sp4_embed_batch(
        handle: *mut std::ffi::c_void,
        h_toks_all: *const i32,
        h_slots_all: *const i32,
        h_pos_all: *const i32,
        m_full: i32,
    ) -> i32;
    pub fn nr_engine_set_ced_swa_min_pos(
        handle: *mut std::ffi::c_void,
        min_pos: i32,
    ) -> i32;
    pub fn nr_engine_sp4_layer_attn_kv(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m_full: i32,
        fuse_prev_ffn_post: i32,
        h_rdma_slab: *mut std::ffi::c_void,
        out_kv_chunk_bytes: *mut usize,
    ) -> i32;
    pub fn nr_engine_sp4_layer_wqb_rope(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m_full: i32,
    ) -> i32;
    pub fn nr_engine_sp4_layer_attn_to_moe_in(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        h_slots_all: *const i32,
        h_pos_all: *const i32,
        m_full: i32,
        kv_chunk_bytes: usize,
        h_rdma_slab: *mut std::ffi::c_void,
        out_moe_chunk_bytes: *mut usize,
    ) -> i32;
    pub fn nr_engine_sp4_layer_shared_expert(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m_full: i32,
    ) -> i32;
    pub fn nr_engine_sp4_layer_shared_expert_w2(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m_full: i32,
    ) -> i32;
    pub fn nr_engine_sp4_layer_moe_w1w3(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m_full: i32,
        moe_chunk_bytes: usize,
        h_rdma_slab: *mut std::ffi::c_void,
    ) -> i32;
    pub fn nr_engine_sp4_layer_w2_wait_copy(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m_full: i32,
        sb: i32,
    ) -> i32;
    pub fn nr_engine_sp4_layer_w2_mxfp8_band(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m_full: i32,
        sb: i32,
        rdma_byte_off: usize,
        chunk_bytes: usize,
        h_rdma_slab: *mut std::ffi::c_void,
    ) -> i32;
    pub fn nr_engine_sp4_layer_w2_mxfp8_reduce4_all(
        handle: *mut std::ffi::c_void,
        m_full: i32,
        chunk_bytes: usize,
        slot_stride: usize,
        h_rdma_slab: *const std::ffi::c_void,
    ) -> i32;
    pub fn nr_engine_sp4_engram_from_a2a(
        handle: *mut std::ffi::c_void,
        layer_id: i32,
        m_sp: i32,
        bucket_stride_bytes: usize,
        max_cnt: i32,
        h_rdma_slab: *const std::ffi::c_void,
    ) -> i32;
    pub fn nr_engine_sp4_layer_ffn_post_only(
        handle: *mut std::ffi::c_void,
        m_full: i32,
    ) -> i32;
    pub fn nr_engine_sp4_wait_pack_event(handle: *mut std::ffi::c_void) -> i32;
    pub fn nr_engine_sp4_wait_moe_meta_event(
        handle: *mut std::ffi::c_void,
        out_meta_off: *mut usize,
        out_meta_chunk_bytes: *mut usize,
    ) -> i32;
    pub fn nr_engine_sp4_sync_tail(
        handle: *mut std::ffi::c_void,
        m_full: i32,
        h_rdma_slab: *mut std::ffi::c_void,
        is_pack: i32,
        out_bytes: *mut usize,
    ) -> i32;
    pub fn nr_engine_sp4_l20_kv_commit_only(
        handle: *mut std::ffi::c_void,
        m_full: i32,
        kv_chunk_bytes: usize,
        h_rdma_slab: *mut std::ffi::c_void,
        commit_swa: i32,
    ) -> i32;
    pub fn nr_engine_sp4_ced_gather_slice(
        handle: *mut std::ffi::c_void,
        src_rank: i32,
        src_loc_off: i32,
        dst_row_off: i32,
        cnt: i32,
        h_rdma_slab: *mut std::ffi::c_void,
        is_pack: i32,
        out_bytes: *mut usize,
    ) -> i32;
    pub fn nr_engine_set_inline_swa_snap(
        handle: *mut std::ffi::c_void,
        slot_id: i32,
        snap_id: i32,
        snap_pos: i32,
    ) -> i32;
    pub fn nr_engine_set_kv_readonly_end(
        handle: *mut std::ffi::c_void,
        slot_id: i32,
        ro_end: i32,
        zero_swa: i32,
    ) -> i32;
    pub fn nr_engine_sp4_set_mb(
        handle: *mut std::ffi::c_void,
        tok_off: i32,
        sp_off: i32,
        kv_off: usize,
        moe_off: usize,
        w2_num_bands: i32,
    ) -> i32;
    pub fn nr_engine_ced_slice_to_sp4(handle: *mut std::ffi::c_void, keep_sp: i32) -> i32;
    pub fn nr_engine_sp4_ced_finalize_gather(handle: *mut std::ffi::c_void, off_l20: i32, keep_l20: i32) -> i32;
    pub fn nr_engine_ced_shift_rows(handle: *mut std::ffi::c_void, cur_m: i32, delta: i32) -> i32;
    pub fn nr_engine_inject_vision_h4(
        handle: *mut std::ffi::c_void,
        h_rows: *const i32,
        h_embeds_bf16: *const u16,
        n_vis: i32,
        m_limit: i32,
    ) -> i32;
    pub fn nr_vision_load_from_mem(data: *const u8, nbytes: usize) -> *mut std::ffi::c_void;
    pub fn nr_vision_trim_scratch(handle: *mut std::ffi::c_void);
    pub fn nr_vision_free(handle: *mut std::ffi::c_void);
    pub fn nr_vision_encode_span_bf16(
        handle: *mut std::ffi::c_void,
        patches_bf16_host: *const u16,
        n_vit_h: i32,
        n_vit_w: i32,
        out_span_bf16_host: *mut u16,
    ) -> i32;
    pub fn nr_engine_set_vocab_mask_batch(
        handle: *mut std::ffi::c_void,
        mask_words: *const u32,
        n_rows: i32,
        n_words: i32,
    ) -> i32;
    pub fn nr_engine_clear_vocab_mask(handle: *mut std::ffi::c_void) -> i32;
    pub fn nr_engine_export_kv_page_batch(
        handle: *mut std::ffi::c_void,
        page_ids: *const i32,
        n_pages: i32,
        out_buf: *mut u8,
    ) -> i32;
    pub fn nr_engine_import_kv_page_batch(
        handle: *mut std::ffi::c_void,
        page_ids: *const i32,
        n_pages: i32,
        in_buf: *const u8,
    ) -> i32;
    pub fn nr_engine_export_slot_swa_state(
        handle: *mut std::ffi::c_void,
        slot: i32,
        snap_id: i32,
        out_swa_fp8: *mut u8,
        out_swa_sc: *mut u8,
        out_carry_ckv: *mut f32,
        out_carry_csc: *mut f32,
        out_dspark_win: *mut u8,
        out_has_dspark: *mut i32,
    ) -> i32;
    pub fn nr_engine_import_slot_swa_state(
        handle: *mut std::ffi::c_void,
        slot: i32,
        snap_id: i32,
        in_swa_fp8: *const u8,
        in_swa_sc: *const u8,
        in_carry_ckv: *const f32,
        in_carry_csc: *const f32,
        in_dspark_win: *const u8,
        has_dspark: i32,
    ) -> i32;
    pub fn nr_engine_gpu_bytes(handle: *mut std::ffi::c_void) -> u64;
    pub fn nr_engine_vmm_shrink(handle: *mut std::ffi::c_void, max_live_page: i32, tight: i32) -> i32;
    pub fn nr_engine_trim_scratch(handle: *mut std::ffi::c_void) -> i32;
    pub fn nr_engine_destroy(handle: *mut std::ffi::c_void);
    // WenFeng Hot-Plug PEFT LoRA & GLP v1-v4 C ABI
    pub fn nr_engine_lora_clear(handle: *mut std::ffi::c_void, adapter_id: i32) -> i32;
    pub fn nr_engine_lora_load_target(
        handle: *mut std::ffi::c_void,
        adapter_id: i32,
        layer_id: i32,
        tgt_id: i32,
        rank: i32,
        scale: f32,
        h_a_bf16: *const u16,
        h_b_bf16: *const u16,
        k: i32,
        n: i32,
    ) -> i32;
    pub fn nr_engine_lora_load_target_sp4(
        handle: *mut std::ffi::c_void,
        adapter_id: i32,
        layer_id: i32,
        tgt_id: i32,
        rank: i32,
        h_a_full: *const u16,
        h_b_full: *const u16,
        k_full: i32,
        n_full: i32,
    ) -> i32;
    pub fn nr_engine_glp_clear(handle: *mut std::ffi::c_void, profile_id: i32) -> i32;
    pub fn nr_engine_glp_load_layer(
        handle: *mut std::ffi::c_void,
        profile_id: i32,
        layer_id: i32,
        rank: i32,
        layer_scale: f32,
        relu_mode: i32,
        h_w_bf16: *const u16,
        h_v_bf16: *const u16,
        h_bias: *const f32,
        h_tau: *const f32,
    ) -> i32;
    pub fn nr_engine_set_batch_plugins(
        handle: *mut std::ffi::c_void,
        h_lora_ids: *const i32,
        h_lora_scales: *const f32,
        h_glp_ids: *const i32,
        h_glp_alphas: *const f32,
        m: i32,
    ) -> i32;
    pub fn nr_engine_set_hidden_probe(handle: *mut std::ffi::c_void, enable: i32) -> i32;
    pub fn nr_engine_read_hidden_probe(handle: *mut std::ffi::c_void, out_bf16: *mut u16) -> i32;
}
