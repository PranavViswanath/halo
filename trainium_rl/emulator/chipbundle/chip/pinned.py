"""Reward runtime pin and bracketed translation (LEDGER 2zt-P; reviewer round 2zs items 1 and 3).

PIN: the reward runtime is the one on the silicon we will check against: the current Neuron release, Neuron 2.34.0
(11/30/2026), which ships neuronx-cc 2.29.16866.0 (our pinned compiler) and aws-neuronx-runtime-lib 2.36.8.0 (Neuron
release notes, index "Latest Component Version" table and components/runtime.html "Version: 2.36"; t1). The traced
translation rules (chip/translate.py: runtimes 2.27 / 2.28 / 2.30, 48 public traces, 81 rules, 0 exceptions) are BRACKETS
for 2.36 until verified on it (silicon queue).

translate_pinned(neff) never guesses semantics and never rejects a row whose semantics are established:
  * non-pseudo opcode: executes as itself (class rule, 0 exceptions on all three traced runtimes) -> bracket xlate.rt_pin;
  * pseudo opcode with traced rules for this engine: the rule; if the traced runtimes disagree (only c1 on SP: 1 WRITE
    on 2.27, 2 on 2.28) the working choice is the newest traced form, the others are listed -> xlate.c1_count;
  * pseudo opcode traced on another engine only (c1 on Activation / PE / DVE / Pool, d8 off Pool): same semantics, the
    traced sequence on this engine -> xlate.c1_untraced / xlate.d8_other;
  * untraced pseudo opcode whose SEMANTICS are established by a cited source (SEMANTICS below): runs its registered
    working choice; alternatives listed -> its registry bracket;
  * anything else (semantics not established) -> listed in `unmodeled` with the reason (build status, item 5 work).
The reward uses the working choices and never penalizes a bracket's spread; every output lists the brackets it touched.
"""
from dataclasses import dataclass, field

from chip import frontend as F, translate as T

PIN = '2.36'
PIN_SOURCE = ('Neuron 2.34.0 (11/30/2026): aws-neuronx-runtime-lib 2.36.8.0, neuronx-cc 2.29.16866.0, nki 0.8.0 '
              '(awsdocs-neuron release-notes/index.html component table; components/runtime.html, compiler.html)')
TRACED = ('2.30', '2.28', '2.27')          # newest first: the working choice comes from the newest traced runtime

# untraced pseudo-ops whose semantics are established; choices = executed sequences; working = index 0
from chip.semantics import PSEUDO as SEMANTICS  # noqa: E402  (2zv: moved, unchanged)


@dataclass
class Pinned:
    runtime: str
    streams: dict                                   # (core, engine) -> [ExecOp]
    brackets: dict = field(default_factory=dict)    # registry id -> {'working': label, 'alternatives': [...], 'rows': n}
    unmodeled: list = field(default_factory=list)   # [(core, engine, index, opcode, reason)]
    faults: list = field(default_factory=list)      # modeled outcomes that stop the program: [(core, engine, index, opcode, outcome)]


def _touch(br, bid, working, alts):
    e = br.setdefault(bid, {'working': working, 'alternatives': alts, 'rows': 0})
    e['rows'] += 1


def translate_pinned(neff, wrap=True):
    if isinstance(neff, str):
        neff = F.load(neff)
    names = T.identity_names(); br = {}; un = []; fl = []; out = {k: [] for k in neff.streams}
    for (core, eng), rows in sorted(neff.streams.items()):
        slot = 0; queues = set(); prev = None
        for r in rows:
            b = f'{r.opcode:02x}'
            if b == 'da' and (prev is None or prev.opcode not in (0xd4, 0xd9)):
                fl.append((core, eng, r.index, r.opcode, 'load error: extension not adjacent to a d4 / d9 it can extend '
                           '(libnrt "extensions must be adjacent to the pseudo they extend")'))
                prev = r; continue
            prev = r
            seqs = {rt: T.KERNEL_RULES[(rt, b, eng)]['seq'] for rt in TRACED if (rt, b, eng) in T.KERNEL_RULES}
            if seqs:
                order = [rt for rt in TRACED if rt in seqs]
                seq = seqs[order[0]]
                distinct = []
                for rt in order:
                    if seqs[rt] not in [d for _, d in distinct]: distinct.append((rt, seqs[rt]))
                if len(distinct) > 1:
                    _touch(br, f'xlate.{b}_count', f'rt {order[0]} form {seq}', [f'rt {rt} form {s}' for rt, s in distinct[1:]])
                _touch(br, 'xlate.rt_pin', f'traced rule (rt {",".join(order)})', ['rule differs on 2.36'])
                ev = f'traced rule rt {",".join(order)}; unverified on {PIN}'
            elif T.is_pseudo(r.opcode):
                other = {(rt, e2): T.KERNEL_RULES[(rt, b2, e2)]['seq'] for (rt, b2, e2) in T.KERNEL_RULES if b2 == b}
                if other:
                    key = sorted(other, key=lambda k: TRACED.index(k[0]))[0]
                    seq = [T._seq_entry(x, key[1])[0] for x in other[key]]
                    alts = sorted({' '.join(T._seq_entry(x, k[1])[0] for x in v) + f' (rt {k[0]} {k[1]})' for k, v in other.items()})
                    _touch(br, {'c1': 'xlate.c1_untraced', 'd8': 'xlate.d8_other'}.get(b, f'xlate.{b}_engine'),
                           f'{" ".join(seq)} (as rt {key[0]} on {key[1]})', alts)
                    ev = f'traced on rt {key[0]} engine {key[1]} only; same semantics on {eng}'
                elif b in SEMANTICS:
                    s = SEMANTICS[b]; seq = s['choices'][0]
                    _touch(br, s['bracket'], s['labels'][0], s['labels'][1:])
                    ev = f"untraced; semantics: {s['semantics']} ({s['source']})"
                else:
                    un.append((core, eng, r.index, r.opcode, f'pseudo opcode {b} '
                               f'({F.opcode_classes().get(r.opcode, ("?", "?"))[1]}): semantics not established (no traced rule, no cited source)'))
                    continue
            else:
                seq = [names.get(b) or f'<{F.opcode_classes().get(r.opcode, ("?", "op_" + b))[1]}>']
                _touch(br, 'xlate.rt_pin', 'identity (class rule)', ['differs on 2.36'])
                ev = 'identity class' + ('' if b in names else ', byte untraced')
            if r.opcode == 0xc1:
                queues.add(T._qname(r.raw))
            for k, x in enumerate(seq):
                nm, e2 = T._seq_entry(x, eng)
                t = T._row_touches(neff, core, eng, r, k); t['evidence'] = ev
                out.setdefault((core, e2), []).append(T.ExecOp(nm, e2, r.index, 'kernel', slot, t))
                slot += 1
        if not wrap:
            continue
        pre = post = None
        for rt in TRACED:
            pre = pre or T.PREAMBLE.get((rt, core, eng)); post = post or T.POSTAMBLE.get((rt, core, eng))
        if pre is None or post is None:
            un.append((core, eng, -1, -1, f'no traced runtime wrapper for {core} {eng}')); continue
        _touch(br, 'xlate.wrapper', 'newest traced template (pre/post)', ['older traced templates', 'differs on 2.36'])
        pre_ops = [T.ExecOp(n, eng, 'runtime', 'pre', off, {'sig': g}) for off, n, g in pre['ops']]
        post_ops = [T.ExecOp(n, eng, 'runtime', 'post', None, {'sig': g}) for n, g in post['ops']]
        if queues and post.get('queue_write_at') is None:
            # the newest template saw no static queue on this engine: take the queue-close position from the newest
            # traced template (any engine of this core) that has one
            alt = [(rt, e2) for rt in TRACED for (r2, c2, e2) in T.POSTAMBLE if r2 == rt and c2 == core
                   and T.POSTAMBLE[(r2, c2, e2)].get('queue_write_at') is not None]
            src = T.POSTAMBLE[(alt[0][0], core, alt[0][1])] if alt else None
            at = min(src['queue_write_at'], len(post_ops)) if src else len(post_ops)
            _touch(br, 'xlate.wrapper', f'queue-close WRITE position as rt {alt[0][0]} {alt[0][1]}' if alt else
                   'queue-close WRITE appended at postamble end', ['other positions'])
            post = dict(post, queue_write_at=at, queues_seen=post.get('queues_seen') or [])
        if queues:
            if len(queues) not in post['queues_seen']:
                _touch(br, 'xlate.wrapper', '(a) one 0x100 WRITE per static queue', ['(b) per-queue WRITE + an extra doorbell'])
            for q in sorted(queues):
                post_ops.insert(post['queue_write_at'], T.ExecOp('WRITE', eng, 'runtime', 'post', None,
                                                                 {'sig': '', 'data': '0x100', 'static_queue_close': q}))
        out[(core, eng)] = pre_ops + out[(core, eng)] + post_ops
    return Pinned(PIN, out, br, un, fl)
