// Internal interface of the command-buffer front end (nvn_api_cmd.c and nvn_api_state.c): the record helpers the
// render-state entry points use.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "gfx.h"
#include "host.h"
#include "nvn_api.h"

#define CMD_OP_RESERVE 24   // room always kept at the end of the recording buffer

static inline cmd_t *cmd_of(const Cpu *c) { return arg_p(c, 0); }

void cmd_reserve_slow(cmd_t *o, size_t need);
void cmd_def_grow(cmd_t *o, uint32_t need);

// Fast-path inline record allocation without zeroing the payload: caller must initialize every byte of the payload
// (including any internal padding if the payload may be byte-hashed by replay/census). Trailing 8-byte alignment pad
// beyond `payload` is zeroed here when `payload & 7`.
static inline void *cmd_rec_raw(cmd_t *o, uint32_t op, size_t payload) {
    uint32_t sz = (uint32_t)((8 + payload + 7) & ~(size_t)7);
    if (__builtin_expect(!o->seg || o->cur + sz + CMD_OP_RESERVE > o->end, 0)) cmd_reserve_slow(o, sz);
    uint8_t *p = o->cur;
    o->cur = p + sz;
    o->hw_used += sz;
    o->last_rec = sz;
    op_hdr h = {op, sz};
    memcpy(p, &h, sizeof h);
    size_t tail = (size_t)(sz - 8) - payload;
    if (tail) memset(p + 8 + payload, 0, tail);
    return p + 8;
}

// Record the byte offset (from o->seg) of a submit-time op (deferred bind, indirect draw snap, counter report, event)
// so resolve_deferred can visit only those ops instead of scanning the entire recording.
static inline void cmd_def_note(cmd_t *o, const void *payload) {
    uint32_t off = (uint32_t)((const uint8_t *)payload - 8 - o->seg);
    if (__builtin_expect(o->def_n == o->def_cap, 0)) cmd_def_grow(o, o->def_n + 1);
    o->def_offs[o->def_n++] = off;
}

// The game sums nvnCommandBufferGetCommandMemoryUsed over recordings to size resource heaps, so usage must be what the
// real NVN push-buffer encoding takes, not our record size. Known encodings (Maxwell methods, from a real recording):
// DrawElements 12 words, DrawElementsBaseVertex 11, BindVertexAttribState 1+16, BindVertexStreamState 16+n,
// BindVertexBuffer 6 words each.
static inline void cmd_hw_fix(cmd_t *o, size_t bytes) {
    o->hw_used += bytes;
    o->hw_used -= o->last_rec;
    o->last_rec = bytes;
}

void *cmd_rec(cmd_t *o, uint32_t op, size_t payload);   // a zeroed payload of one record
#define REC(o, OP, T) ((T *)cmd_rec((o), (OP), sizeof(T)))
#define REC_RAW(o, OP, T) ((T *)cmd_rec_raw((o), (OP), sizeof(T)))
// Array-carrying binds take the prefix fields plus n elements; the replay reads only the first n.
#define RECN(o, OP, T, ARR, N) ((T *)cmd_rec((o), (OP), offsetof(T, ARR) + sizeof(((T *)0)->ARR[0]) * (size_t)(N)))
#define RECN_RAW(o, OP, T, ARR, N) ((T *)cmd_rec_raw((o), (OP), offsetof(T, ARR) + sizeof(((T *)0)->ARR[0]) * (size_t)(N)))
// nvn_rec_census.c, MKW_REC_CENSUS: the lead of each submit's draws over their recordings' end
extern int nvn_rc_flag, nvn_rf_flag;
int nvn_rc_on(void);
static inline int nvn_rc_fast_on(void) {
    int v = __atomic_load_n(&nvn_rc_flag, __ATOMIC_RELAXED);
    return v >= 0 ? v : nvn_rc_on();
}
void nvn_rc_begin(const void *cmd);
void nvn_rc_inline(const void *cmd, uint64_t handle);
void nvn_rc_end(const void *cmd, const uint8_t *copy);
void nvn_rc_def(uint64_t reads, uint64_t changed);
void nvn_rc_submit(const uint64_t *handles, int n);
int nvn_rf_on(void);                 // nvn_rec_fixed.c: MKW_REC_CENSUS=fixed, what the recordings called again hold
static inline int nvn_rf_fast_on(void) {
    int v = __atomic_load_n(&nvn_rf_flag, __ATOMIC_RELAXED);
    return v >= 0 ? v : nvn_rf_on();
}
void nvn_rf_call(uint64_t handle);   // a recording called (inlined) into another
void nvn_rf_submit(void);            // every submit: the census line every 1500
int nvn_rs_on(void);                 // nvn_rec_seq.c: 1 when MKW_REC_CENSUS=seq or MKW_REC_DUMP is active
void nvn_rs_op(const uint8_t *p);    // nvn_rec_seq.c: MKW_REC_CENSUS=seq, each op of a submit as resolve_deferred walks it
void nvn_rs_end(void);               // the submit's walk done: compared with the previous big submit
void cmd_copy_view(view_t *dst, uint8_t *has, const NVNtextureView *v);
const tex_t *cmd_tex_pin(const NVNtexture *nt);
uint64_t cmd_pin_count(void);   // texture pins kept (MKW_PRIV_LOG)
// nvn_cmd_copies.c: the recording copies behind command handles. by_command: keyed by command memory (a recording made
// without control memory), released when the game adds that command memory again; otherwise by control memory.
uint8_t *cmd_copy_flatten(const uint8_t *p, size_t n);   // the recording [p, p + n) copied into one checked block
uint8_t *cmd_seg_resize(uint8_t *seg, size_t used, size_t cap, size_t *got);   // a recording buffer (a block)
void cmd_seg_free(uint8_t *seg);
int cmd_copy_takes(size_t n);                 // MKW_REC_HANDOVER: a recording of n bytes hands its buffer over
uint8_t *cmd_copy_take(uint8_t *seg, size_t n);   // the recording in its buffer becomes the copy, checked
void cmd_copy_set_def_offs(uint8_t *copy, const uint32_t *offs, uint32_t n);   // attach submit-time op offsets to copy
int cmd_copy_def_list(uint64_t handle, const uint32_t **offs, uint32_t *n);    // 1 if copy has a valid side-list
void cmd_copy_add(int by_command, uintptr_t lo, uintptr_t hi, uint8_t *copy);
void cmd_copies_release(int by_command, uintptr_t lo, uintptr_t hi);
uint64_t cmd_copy_touch(uint64_t handle, uint64_t now, const char *what);   // marked used by submission now; its bytes
uint64_t cmd_copy_touch_info(uint64_t handle, uint64_t now, const char *what, const uint32_t **def_offs,
                             uint32_t *def_n, int *def_valid);
void cmd_copy_touch_batch(const uint64_t *handles, int n, uint64_t now, const char *what, uint64_t *bytes_out);
uint64_t cmd_submit_next(void);                                             // the next submission's number
void cmd_copies_claim_async(const uint64_t *handles, uint64_t *out, int n, uint64_t now);
void cmd_copy_set_deferred(uint64_t handle, int some);
