"""The ONE home of sourced semantics that are not field layouts (LEDGER 2zv, step 1: the duplicate SEMANTICS dicts of
chip/pinned.py and chip/meaning.py merged here, values unchanged).
PSEUDO: runtime pseudo-ops whose load-time translation is established in meaning but whose form is a bracket: run as the
        registry working choice (chip/pinned.py); keyed by opcode byte (hex string).
UB:     the modeled outcome of each meaning gate (value outside the hardware's / runtime's legal range), keyed by gate.
"""
PSEUDO = {
    # 2zu-C (sub-builder) reproduced 2zw-C: field placement (cf name = def.json queue instance; d9 ctype byte 14 on 22 builds)
    # and the libnrt 2.36.8 call list (disassembly names: add_drain, add_semaphore_set, psqs_swap_queue_internal ->
    # add_dma_rearm_bcast, add_str32_imm_addr_v3, add_dma_tail_inc_bcast). Order inside the translators and row counts: open.
    'cf': dict(name='PseudoDMASwapQueueSet', bracket='xlate.cf',
               semantics='load: bytes 12-31 name a queue instance (def.json dma_queue.<q>.queue_instances; unknown name = load '
                         'error). Executed: DRAIN with the cf wait event; if reset_semaphores (60-63) a SEMAPHORE SET 0 per queue '
                         'semaphore; rearm of the queue rings to the instance (base / size writes, s2m prefetch tail increment; '
                         'skipped if no_rearm, byte 59); DRAIN with the cf update event. Later c1 block k = block k of this instance.',
               source='libnrt 2.36.8 translate_one_pseudo_swap_queue_set_v2 / psqs_insert_qsi_swap / psqs_swap_queue_internal '
                      '(tests/coll_2zu/xref/psqs_raw.txt, t2 code); NIR join C3 (tests/coll_2zu)',
               choices=[['DRAIN', 'SEM_SET*nsem', 'REARM_WRITES', 'DRAIN']],
               labels=['(a) DRAIN + nsem SEMAPHORE SET + rearm writes (count per queue = bracket) + DRAIN']),
    'd9': dict(name='PseudoTriggerCollective2', bracket='xlate.d9',
               semantics='load: must be followed by its da (else load error); update event must increment a semaphore; the '
                         'collective (ctype byte 14, op 12, dtype 13, cc_dim 15, replica group = def.json replica_groups) is '
                         'enqueued to the runtime collectives engine; the row becomes one trigger write. Executed: after the wait '
                         'event the collective runs (per-ctype functional table, tests/coll_2zu/PROPOSED.md section C, nki 0.8.0 '
                         'collectives docstrings); completion increments the update semaphore (FINAL row of a chain only).',
               source='libnrt 2.36.8 instr_col_translate_ptc2_full / instr_col_add (tests/coll_2zu/xref/nrt_d9.txt, t2 code); '
                      'NIR joins D1-D21; nki 0.8.0 nki/collectives/__init__.pyi (t1)',
               choices=[['WRITE'], ['NOP']],
               labels=['(a) one WR32 to the collectives trigger address (data 1 or 0x10000)', '(b) one NOP (runtime mode flag)']),
    'd5': dict(name='PseudoSyncBarrier', bracket='xlate.d5',
               semantics='all-engine barrier: no engine issues past its d5 until all 5 engines have issued theirs',
               source='REGISTRY ctl.d5_semantics (compiler strings bir::InstAllEngineBarrier -> nir.PseudoSyncBarrier, t2; '
                      'emitted on all 5 streams at block boundaries, LEDGER 2y5); libnrt ib_add_vnc_all_engine_barrier (2zr, t2 by name)',
               choices=[['DRAIN', 'EVENT_SEMAPHORE', 'DRAIN'], ['EVENT_SEMAPHORE'], ['EVENT_SEMAPHORE']],
               labels=['(a) runtime ring, 54 + 2(p-1) x 40.5 ns', '(b) one wait-all, 31 ns', '(c) ring without DRAINs']),
    'ce': dict(name='PseudoTensorLoad', bracket='xlate.reg_mem',
               semantics='load an SBUF word into a sequencer register (register <- memory)',
               source='arch/FIELDS_2z.md ce (decoded, 4 fields; the loaded register is read by later a9 / address forms, 2z); '
                      'the runtime itself executes TENSOR_LOAD $R (2zs-T wrapper, t3)',
               choices=[['TENSOR_LOAD'], ['DRAIN', 'TENSOR_LOAD']], labels=['(a) TENSOR_LOAD, 1 slot', '(b) DRAIN + TENSOR_LOAD']),
    'cd': dict(name='PseudoTensorStore', bracket='xlate.reg_mem',
               semantics='store a sequencer register to SBUF (memory <- register)',
               source='arch/FIELDS_2z.md cd (decoded, 2 fields, same frame as ce)',
               choices=[['TENSOR_STORE'], ['DRAIN', 'TENSOR_STORE']], labels=['(a) TENSOR_STORE, 1 slot', '(b) DRAIN + TENSOR_STORE']),
    'da': dict(name='PseudoExtension', bracket='xlate.da',
               semantics='load-time extension of the row before it (d4 indirect / transpose / gather-transpose / dma_compute, '
                         'or d9 collective): carries bound sizes, index channels, compute_op, transpose tile; consumed by the '
                         'runtime while translating that row, not an engine instruction',
               source='libnrt 2.36.8 strings (coordinator-verified): "extensions must be adjacent to the pseudo they extend", '
                      '"Pseudo dma indirect1d / transpose / gather transpose instruction must be followed by extension", '
                      '"padding NOPs at NEFF PC %lu, slot %u/%u"; compiler NIR names nir.PseudoDmaExt / '
                      'nir.PseudoTriggerCollective2Ext (LEDGER 2zt-D, sub-builder, NIR join)',
               choices=[[], ['NOP']], labels=['(a) consumed at load, 0 slots', '(b) one padding NOP slot']),
    'dd': dict(name='PseudoBranchPrefetchHint', bracket='xlate.dd',
               semantics='instruction-prefetch hint for a branch target: no architectural (data or control) effect',
               source='arch/FIELDS_2z.md dd (decoded, 2 fields); OPCODES.md b5 BranchPrefetchHint (t2)',
               choices=[[], ['BRANCH_PREFETCH_HINT']], labels=['(a) nothing, 0 slots', '(b) b5 hint, 1 slot']),
}


RT = 'libnrt 2.36.8 strings (strings of neurontools rt opt/aws/neuron/lib/libnrt.so.2.36.8.0; LEDGER 2zt-D)'
UB = {
    # gate: (model, source, silicon trace that would settle it when the model is undefined_behaviour)
    'M-WAIT': ('execution_timeout', RT + ": '(FATAL-RT-UNDEFINED-STATE) ... execution timeout (%u ms) on model %s, waiting for "
               "execution completion notification', NEURON_RT_EXEC_TIMEOUT (a wait no increment can satisfy never retires)", None),
    'M-EXT': ('load_error', RT + ": '[ENG %s] pseudo extension follows padding NOPs ...; extensions must be adjacent to the pseudo they "
              "extend', 'Pseudo dma indirect1d instruction must be followed by extension'; libwalrus 'an unpaired Ext is unsupported'", None),
    'M-LABEL': ('load_error', RT + ": pseudo branch / DMA trigger translation resolves labels and queue blocks at load "
                "('Failed to find queue instance set %s ...', 'Invalid target relative offset'); an unresolvable target fails the load", None),
    'M-DRAM': ('undefined_behaviour', 'DGE rows with a bound-check register: runtime OOB error (libnrt "scatter/gather (indirect memory copy '
               'via scalar DGE) out-of-bound access"; nki dma_copy oob_mode error|skip docstring); static DMA beyond a tensor: no source',
               'raw d4 row whose HBM extent passes the def.json var size by 64 B into a neighbouring var with a sentinel; read both '
               'tensors back (corrupted neighbour = address passes through; NRT error = checked)'),
    'M-SEM': ('undefined_behaviour', RT + ": 'Runtime supports maximum of %u semaphores per queue set' (load check on the queue set); a "
              "completion semaphore outside the queue's set has no source",
              'raw d4 with byte 13 = a semaphore outside its queue semaphore_set and a waiter on that id; capture the trace: which semaphore '
              'the completion increments (EVENT_SEMAPHORE rows) or an NRT load error'),
    'M-ENUM': ('undefined_behaviour', 'compile-time ISA validation names every enum (neuron_isa_tpb_pybind / libwalrus "invalid enum value 0x%x for '
               '%s"); pseudo-op address kinds: libnrt "Invalid pseudo addr 8 marker type 0x%x" (load error)',
               'raw row with the out-of-set code via inline_asm_bytes on one engine, output tensor pre-filled with a sentinel; read back + '
               'NRT status'),
    'M-ADDR': ('undefined_behaviour', 'SBUF 128 x 224 KiB (trainium2_arch.rst:39); behaviour beyond it has no AWS source',
               'raw tensor_copy row (0x46) with dst offset 229,376 - 8 and 16 elements; read partitions p and p+1 back (wrap into the next '
               'partition / truncation / NRT error)'),
    'M-PSUM': ('undefined_behaviour', 'PSUM 16 KiB per partition, 2 KiB banks (trainium_inferentia2_arch.rst:78, :790)',
               'raw Matmul (0x02) whose output crosses a 2 KiB bank; read both banks back'),
    'M-PART': ('undefined_behaviour', '128 partitions (trainium2_arch.rst:39)',
               'raw row with start partition 120 and 16 partitions; read partitions 120-127 and 0-7 back'),
    'M-NUM': ('undefined_behaviour', 'num_elem u16; neuronx-cc 2.29 never emits 0 (REFUSALS 26)',
              'raw tensor_copy with num 0 in one dim; read the dst back and the instruction duration in the profile'),
    'M-REG': ('undefined_behaviour', '64 registers per engine (api-nki-isa-misc.md:1100); initial register contents have no source',
              'raw a8 AluOp reading a register no row wrote, result moved to SBUF by cd PseudoTensorStore; read back on several runs'),
    'M-FLAG': ('undefined_behaviour', 'flag fields 0 / 1 (decode table values)',
               'raw row with the flag byte = 2; compare output with flag 0 and 1 runs'),
}
