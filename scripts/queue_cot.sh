#!/usr/bin/env bash
# Long reasoning, greedy (2026-11-24): what does quantizing from the first
# token cost when the answer accuracy does not move?
#
# Sampled runs (T=0.6, Qwen3-4B-Thinking-2507) showed the reasoning getting
# longer at 2 bits while the accuracy stayed: MATH500 5053 -> 5334, AIME
# 13473 -> 15439, GPQA 9247 -> 10251 (median generated tokens, BF16 -> 2-bit).
# Unpaired samples, so noise is mixed in. Greedy makes the runs paired by
# question: the length difference per question is then the quantizer's own.
#
#   g_bf16, g_oscar2, g_oscar4, g_k16v2    MATH500, n=${COT_N:-20}, 16384 cap
#   g_k3v2     uniform K@3, V@2 (the simplest thing to buy with extra memory)
#   k_<mode>   2-bit plus K@4 for the tokens the keep ladder names (the
#              token-level hot set only, no per-layer log):
#              every | cool<W>[_k16] | drop<W>
#   k_b<W>_<score>      a fixed count of W tokens keeps K@4; past it the
#              lowest by <score> go: age (steps since last hot) | ema
#              (decayed attention mass) | pos (the newest positions: by
#              position, not by reads)
#   k_t<L>_<score>[_d]  a total budget: the memory of L tokens at 2 bits. All
#              K@4 up to 2L/3 tokens, then 2 (L - length) stay, by <score>;
#              _d: a token that lost its place never comes back
#
# The runs are appended to the watchdog manifest (one process per card).
#   usage: queue_cot.sh <gpu> <arm> [<arm> ...]
set -u
cd /home/daodao/Develop/DartKVMQ
GPU="$1"; shift
PY=/home/daodao/anaconda3/envs/dart312/bin/python
QWEN=/mnt/new1t/models/Qwen3-4B-Thinking-2507
QROT=external/oscar-rotationzoo/Qwen3-4B-Thinking-2507/seq20000_prompt83_group128
OUT=results/a_phase
ENVV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DARTKV_TMAX=85 DARTKV_TRESUME=78 DARTKV_TINTRA=86 DARTKV_TINTRA_RESUME=84 DARTKV_COOLDOWN=0"
# COT_TASK=aime: the second long-reasoning task (10 problems, 32768 cap);
# its files are cot_aime_<arm> and are compared with cot_aime_g_bf16
if [ "${COT_TASK:-math500}" = aime ]; then
  PREFIX="aime_"
  base="$PY -u -I scripts/run_bench.py --model $QWEN --task aime --aime-official external/PM-KVQ/datasets/aime \
    --n ${COT_N:-10} --max-new 32768 --greedy --param-dtype bf16 --phase A --out $OUT \
    --oscar-k-rot $QROT/k_rotation_qqt_r_h_pbr.pt --oscar-v-rot $QROT/v_rotation_sst_r_h_pbr.pt"
elif [ "${COT_TASK:-math500}" = gpqa ]; then
  # COT_TASK=gpqa: a third long-reasoning task (GPQA-Diamond, n=${COT_N:-20},
  # 16384 cap); its files are cot_gpqa_<arm>, compared with cot_gpqa_g_bf16
  PREFIX="gpqa_"
  base="$PY -u -I scripts/run_bench.py --model $QWEN --task gpqa --n ${COT_N:-20} \
    --max-new 16384 --greedy --param-dtype bf16 --phase A --out $OUT \
    --oscar-k-rot $QROT/k_rotation_qqt_r_h_pbr.pt --oscar-v-rot $QROT/v_rotation_sst_r_h_pbr.pt"
else
  PREFIX=""
  base="$PY -u -I scripts/run_bench.py --model $QWEN --task math500 --n ${COT_N:-20} \
    --max-new 16384 --greedy --param-dtype bf16 --phase A --out $OUT \
    --oscar-k-rot $QROT/k_rotation_qqt_r_h_pbr.pt --oscar-v-rot $QROT/v_rotation_sst_r_h_pbr.pt"
fi
# COT_MODEL=r1d7b: DeepSeek-R1-Distill-Qwen-7B, a second reasoning model
# (2026-11-26). Its rotation was calibrated here on 11-18
# (configs/oscar/r1d7b.pt). Tags are cot_r1d7b_<arm> and are compared
# within the model; the cap is the one the earlier R1 runs used.
if [ "${COT_MODEL:-}" = r1d7b ]; then
  case "${COT_TASK:-math500}" in
    math500) base="$PY -u -I scripts/run_bench.py --model /mnt/new1t/models/DeepSeek-R1-Distill-Qwen-7B \
      --task math500 --n ${COT_N:-20} --max-new 12288 --greedy --param-dtype bf16 --phase A --out $OUT \
      --oscar-k-rot configs/oscar/r1d7b.pt --oscar-v-rot configs/oscar/r1d7b.pt" ;;
    *) echo "COT_MODEL=r1d7b supports math500 only for now" >&2 ;;
  esac
  PREFIX="r1d7b_"
fi
# COT_MODEL=r1d7bo (2026-11-26): the same model with its rotation calibrated
# by the official pipeline (scripts/calibrate_oscar_official.py ->
# configs/oscar/r1d7b_official.pt). r1d7b.pt (11-18) came from the old
# calibrate_oscar.py, which pairs one query head per KV head and takes the
# pre-RoPE projections; with it the 2-bit run broke down on this model (0/10
# at the first checkpoint, every trace at the cap). Tags are cot_r1d7bo_<arm>,
# set against cot_r1d7b_g_bf16 (the model and the cap are the same)
if [ "${COT_MODEL:-}" = r1d7bo ]; then
  case "${COT_TASK:-math500}" in
    math500) base="$PY -u -I scripts/run_bench.py --model /mnt/new1t/models/DeepSeek-R1-Distill-Qwen-7B \
      --task math500 --n ${COT_N:-20} --max-new 12288 --greedy --param-dtype bf16 --phase A --out $OUT \
      --oscar-k-rot configs/oscar/r1d7b_official.pt --oscar-v-rot configs/oscar/r1d7b_official.pt" ;;
    *) echo "COT_MODEL=r1d7bo supports math500 only for now" >&2 ;;
  esac
  PREFIX="r1d7bo_"
fi
o2="--method oscar_recent --bits 2 --official-config --oscar-sink 64 --oscar-recent 256"
lite="--method oscar_refine --bits 2 --official-config --oscar-sink 64 --oscar-recent 256 \
  --oscar-refine-topk 0 --oscar-refine-bits 4 --oscar-refine-scope k"

for arm_all in "$@"; do
  # fast_<arm> (2026-11-26): the same arm with the cache quantizing 64 tokens
  # per pass instead of one per decode step (DARTKV_SEAL_BATCH=64). The tag
  # keeps the fast_ prefix, so the run can be set against the one-per-step
  # run of the same arm: same lengths, less wall time
  # Prefixes on an arm name, any number of them, each turning one switch on
  # (2026-11-26); the tag keeps them all
  #   fast_   the cache quantizes 64 tokens per pass (DARTKV_SEAL_BATCH=64)
  #   h_      a token is read when any layer and head reads it
  #           (DARTKV_REFINE_HOT=heads); the pooled average is the default
  #   e<R>_   a middle token not read for R steps is evicted (DARTKV_REFINE_EVICT=R);
  #           e<R>p<W>_ (W empty: 64) also evicts at the end of the prefill what
  #           the last W positions of the prompt did not read
  #   w<W>_   the control that uses no read record, a sliding window of W
  #           (DARTKV_REFINE_EVICT_POS=W): the newest W middle tokens stay
  #   c<W>_   a hard cap of W tokens (DARTKV_REFINE_EVICT_CAP=W): past it the
  #           lowest-ranked middle tokens go, by the read signal the ladder
  #           keeps (refine_score mass: decayed attention) or else by the steps
  #           since the last read. With refine_score mass the signal starts
  #           from what the end of the prompt read (DARTKV_REFINE_EVICT_PREFILL=64)
  arm="$arm_all"; FAST=""; EVICT=""; HOT=""
  while :; do
    case "$arm" in
      fast_*) arm="${arm#fast_}"; FAST="DARTKV_SEAL_BATCH=64 " ;;
      h_*) arm="${arm#h_}"; HOT="DARTKV_REFINE_HOT=heads " ;;
      e[0-9]*_*) r="${arm#e}"; r="${r%%_*}"; EVICT="DARTKV_REFINE_EVICT=${r%%p*} "
                 case "$r" in *p*) w="${r#*p}"; EVICT="${EVICT}DARTKV_REFINE_EVICT_PREFILL=${w:-64} " ;; esac
                 arm="${arm#*_}" ;;
      w[0-9]*_*) ww="${arm#w}"; EVICT="DARTKV_REFINE_EVICT_POS=${ww%%_*} "; arm="${arm#*_}" ;;
      c[0-9]*_*) cc="${arm#c}"; EVICT="DARTKV_REFINE_EVICT_CAP=${cc%%_*} DARTKV_REFINE_EVICT_PREFILL=64 "; arm="${arm#*_}" ;;
      # s<s>_   with a cap: every token the signal keeps brings its s
      #           neighbours on both sides (DARTKV_REFINE_EVICT_SPAN=s)
      s[0-9]*_*) ss="${arm#s}"; EVICT="${EVICT}DARTKV_REFINE_EVICT_SPAN=${ss%%_*} "; arm="${arm#*_}" ;;
      # rh2o_ / rsnapkv_ (2026-11-27): with a cap, the middle is ranked by
      # H2O's or SnapKV's rule instead of the signal
      # (DARTKV_REFINE_EVICT_RULE); the baselines of row 15
      rh2o_*) arm="${arm#rh2o_}"; EVICT="${EVICT}DARTKV_REFINE_EVICT_RULE=h2o " ;;
      rsnapkv_*) arm="${arm#rsnapkv_}"; EVICT="${EVICT}DARTKV_REFINE_EVICT_RULE=snapkv " ;;
      # emalive_ (2026-12-09 23:15): with a cap and a budget of 0 the decayed
      #           signal is updated every step (DARTKV_REFINE_EMA_ALWAYS=1), so
      #           the cap evicts by what is read at the time. Without it, and
      #           that is how every c<W>_g_log2m group ran, the signal never
      #           moves after the prefill: the prompt keeps its seeded value,
      #           every generated token sits at 0, and the cap evicts the
      #           oldest generated tokens first whatever was read (c8192: the
      #           oldest run of generated tokens in 29 of 29 AIME items). It
      #           goes after c<W>_ in the name: the cap prefix sets EVICT afresh.
      #           Needs the code of 2026-12-09 23:10: before it the first decode
      #           step raised on a prompt shorter than the window and the log
      #           was switched off (28 of 30 items of the 12-08 run).
      #           fast_n30_c8192_emalive_g_log2m -> cot_aime_fast_n30_c8192_emalive_g_log2m
      emalive_*) arm="${arm#emalive_}"; EVICT="${EVICT}DARTKV_REFINE_EMA_ALWAYS=1 " ;;
      # h2r<P>_ (2026-11-28 12:20): DARTKV_REFINE_H2O_RECENT=0.<P>, the share of the cap the
      #           H2O rule hands to the newest tokens whatever they got (20 by default:
      #           about 409 of the 1728 that the score may choose). With rh2o_ it separates
      #           the H2O score from that share: row 15, H2O made MATH500 longer (3 -> 10
      #           items at the cap) and the two causes were not told apart. Write it after rh2o_
      h2r[0-9]*_*) hr="${arm#h2r}"; hr="${hr%%_*}"; EVICT="${EVICT}DARTKV_REFINE_H2O_RECENT=0.${hr} "; arm="${arm#*_}" ;;
      # dump_ (2026-11-28 14:00): DARTKV_REFINE_DUMP=results/reads_cot_<group name without
      #           "cot_">, the per-token counters of the run saved item by item (is the
      #           problem statement still there at the end of a long reasoning). After the
      #           cap, c<W>_ starts the switches afresh: fast_c5888_dump_g_log2m
      dump_*) EVICT="${EVICT}DARTKV_REFINE_DUMP=results/reads_cot_${PREFIX}${arm_all} "; arm="${arm#dump_}" ;;
      # n30_ (2026-11-28 16:30): in the name only. The group name carries no item count,
      #           so a run with more items needs another name or it would overwrite the
      #           10-item files. Call with COT_N=30: the AIME task has the 30 problems of
      #           2024; fast_n30_c5888_g_log2m -> cot_aime_fast_n30_c5888_g_log2m
      n30_*) arm="${arm#n30_}" ;;
      # n100_ (2026-12-09 20:40): the same, in the name only. E1's second task
      #           is the first 100 of MATH500 (paper draft 5.6, table 11): call
      #           with COT_N=100. fast_n100_kp4096_mass -> cot_fast_n100_kp4096_mass,
      #           set against the AIME groups of the same arm (fast_n30_)
      n100_*) arm="${arm#n100_}" ;;
      # gf_ (2026-11-28 21:40): DARTKV_REFINE_EVICT_GEN_FIRST=1, under the cap the tokens
      #           the model generated go before the prompt's. On a long reasoning it
      #           may cost the model its own earlier steps: is a cap that keeps the
      #           problem statement and 256 tokens of thought enough? After the cap,
      #           c<W>_: fast_c5888_gf_g_log2m
      gf_*) EVICT="${EVICT}DARTKV_REFINE_EVICT_GEN_FIRST=1 "; arm="${arm#gf_}" ;;
      # sk<kind>_ (2026-11-30 08:20): as on Lr_ and Qt_ (queue_ladder.sh), the kind of the
      #           decayed signal that ranks the middle under a cap
      #           (DARTKV_REFINE_SIGNAL_KIND): vdev | hmax. After the cap:
      #           fast_c5888_skhmax_g_log2m
      skvdev_*) EVICT="${EVICT}DARTKV_REFINE_SIGNAL_KIND=vdev "; arm="${arm#skvdev_}" ;;
      skhmax_*) EVICT="${EVICT}DARTKV_REFINE_SIGNAL_KIND=hmax "; arm="${arm#skhmax_}" ;;
      # sknorm_ (2026-12-03 23:5x): the same with K's norm as the signal (paper draft 5.6, E8)
      sknorm_*) EVICT="${EVICT}DARTKV_REFINE_SIGNAL_KIND=knorm "; arm="${arm#sknorm_}" ;;
      # mn64k_ (2026-12-12 14:3x): the generation cap raised to 65,536. The arm's
      #           own --max-new 32768 stays in the command and --max-new 65536 is
      #           appended after it (argparse keeps the last one); nothing else
      #           changes. The cap control of 12-10 16:34 and 12-12 07:40: of the
      #           items an evicting group loses, how many are only unfinished.
      #           Qwen3-4B-Thinking-2507 reads 262,144 positions natively.
      #           Call with COT_TASK=aime COT_N=30:
      #           fast_n30_mn64k_kq4096_mass -> cot_aime_fast_n30_mn64k_kq4096_mass
      #           The AIME groups it is set against were queued with
      #           DARTKV_REFINE_READLOG=0 (the per-layer reading log off; diagnostic
      #           only), so the prefix adds it too. Write it after fast_, whose
      #           variable it extends: fast_n30_mn64k_<arm>.
      mn64k_*) MX="--max-new 65536"; FAST="${FAST}DARTKV_REFINE_READLOG=0 "; arm="${arm#mn64k_}" ;;
      # mn32k_ (2026-12-12 17:5x): the same mechanics as mn64k_, at 32,768 and
      #           for MATH500 (the AIME twin is mn64k_; 4B reads 262,144
      #           positions natively, 32,768 needs no extra context). Why:
      #           the items the three-tier rule loses at 16,384 are "answer
      #           in hand, won't stop" (the AIME Q12 kind: the first answer
      #           no later than bf16's, then no box to the cap), not the
      #           verbatim loop (the Q4 kind; none of the 81 cap items of the
      #           seven done MATH500 groups goes over 20 percent verbatim
      #           repeat). Of those, how many stop given twice the room.
      #           No READLOG switch: the MATH500 groups it is set against
      #           were queued without it. Call with COT_N=100, after n100_:
      #           n100_mn32k_g_bf16, fast_n100_mn32k_kq4096_mass. Every arm
      #           of one invocation must carry the prefix (MX is not reset
      #           between arms).
      mn32k_*) MX="--max-new 32768"; arm="${arm#mn32k_}" ;;
      *) break ;;
    esac
  done
  name="cot_${PREFIX}${arm_all}"
  case "$arm" in
    g_bf16)   cmd="$base --method full --tag $name" ;;
    # the same configuration run again: how much two runs of one setting
    # differ is the floor below which no quantization effect can be seen
    g_bf16b)  cmd="$base --method full --tag $name" ;;
    g_oscar2b) cmd="$base $o2 --tag $name" ;;
    g_oscar2) cmd="$base $o2 --tag $name" ;;
    g_oscar4) cmd="$base $o2 --bits 4 --tag $name" ;;
    g_k16v2)  cmd="$base $o2 --oscar-k-bits 16 --oscar-v-bits 2 --tag $name" ;;
    # uniform K@3, V@2: the simplest thing to buy with the same extra memory
    g_k3v2)   cmd="$base $o2 --oscar-k-bits 3 --oscar-v-bits 2 --tag $name" ;;
    k_every)  cmd="$base $lite --oscar-refine-keep every --tag $name" ;;
    # 2-bit through oscar_refine with the read log on and no refined copy
    # (2026-11-26): the cache g_oscar2 serves, so that eviction (e<R>_) has
    # the reads to follow; on its own it is the twin of an evicting run
    g_log2)   cmd="$base $lite --tag $name" ;;
    # K@4 on every token that is still there (2026-11-26): with e<R>_ the mix
    # of bits is 0 and 4, without it this is K@4 everywhere by another road
    k_all)    cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget 1000000000 --oscar-refine-score age --tag $name" ;;
    # g_log2m (2026-11-27): g_log2 with a ladder of zero refined places ranked by
    # the mass signal (refine_score mass), so that eviction ranks by decayed
    # attention; k_allm: k_all ranked by the mass signal
    g_log2m)  cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget 0 --oscar-refine-score mass --tag $name" ;;
    k_allm)   cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget 1000000000 --oscar-refine-score mass --tag $name" ;;
    # g_log2age (2026-12-03 23:5x): g_log2m with the ladder ranked by how long ago
    #       a token was last read (paper draft 5.6, E8: the signal without decay)
    g_log2age) cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget 0 --oscar-refine-score age --tag $name" ;;
    # k_allmkv (2026-12-03 23:5x): k_allm with V@4 on what is left as well
    #       (--oscar-refine-scope kv, after $lite's scope k: the last flag wins),
    #       the V@4 cell of the paper draft 5.6 (E4)
    k_allmkv) cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget 1000000000 --oscar-refine-scope kv --oscar-refine-score mass --tag $name" ;;
    k_cool* | k_drop*)
      # k_<mode><W>[_k16]: keep mode (cool: served again if hot again; drop:
      # never comes back), window W, refined copy 4-bit or 16-bit
      mode="${arm#k_}"; mode="${mode%%[0-9]*}"
      w="${arm#*"$mode"}"; w="${w%%_*}"
      rb=4; case "$arm" in *_k16) rb=16 ;; esac
      cmd="$base $lite --oscar-refine-bits $rb --oscar-refine-keep $mode --oscar-refine-cool $w --tag $name" ;;
    k_b[0-9]*)
      # k_b<width>_<score>: budget-triggered. Nothing is compressed while the
      # quantized part is no longer than <width> tokens; past it the coldest
      # tokens go to the base bits, by <score> (age: time since last hot;
      # ema: decayed attention mass, time scale EMA_W steps) and a token
      # that heats up again comes back
      rest="${arm#k_b}"; width="${rest%%_*}"; score="${rest#*_}"
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget $width --oscar-refine-score $score --oscar-refine-cool ${EMA_W:-256} --tag $name" ;;
    k_bd[0-9]*)
      # k_bd<width>_<score>: the fixed count of k_b<width>_<score>, but a
      # token that lost its place never comes back (its refined copy is freed)
      rest="${arm#k_bd}"; width="${rest%%_*}"; score="${rest#*_}"
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget $width --oscar-refine-score $score --oscar-refine-demote discard --tag $name" ;;
    k_t[0-9]*b[0-9]*)
      # k_t<L>b<N>_<score>[_d] (2026-11-26): k_t<L>_<score>[_d] with a floor of
      # N refined places that stays at the end of the budget and past it
      # (DARTKV_REFINE_FLOOR=N). The user set N = 512 on 11-26
      rest="${arm#k_t}"; total="${rest%%b*}"; rest="${rest#*b}"; floor="${rest%%_*}"
      score="${rest#*_}"; score="${score%_d}"
      demote=recover; case "$arm" in *_d) demote=discard ;; esac
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget 100000000 --oscar-refine-total $total --oscar-refine-score $score --oscar-refine-demote $demote --tag $name"
      FAST="DARTKV_REFINE_FLOOR=$floor $FAST" ;;
    k_t[0-9]*)
      # k_t<L>_<score>[_d]: a total budget, the memory of L tokens at 2 bits.
      # Up to 2L/3 tokens everything keeps K@4; past it 2 (L - length) do,
      # ranked by <score> (age | pos). _d: a token that lost its place never
      # comes back, as when its refined copy has been freed
      rest="${arm#k_t}"; total="${rest%%_*}"; score="${rest#*_}"; score="${score%_d}"
      demote=recover; case "$arm" in *_d) demote=discard ;; esac
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget 100000000 --oscar-refine-total $total --oscar-refine-score $score --oscar-refine-demote $demote --tag $name" ;;
    k_tf[0-9]*)
      # k_tf<L>_<score>[_d] (2026-11-26): k_t<L>_<score>[_d] with a floor.
      # Without one every refined place is gone at t = L and what is left is
      # the base layout; with it FLOOR places (default 1024, DARTKV_REFINE_FLOOR)
      # stay refined at the end of the budget and past it, for at most FLOOR
      # tokens' K at 2 extra bits on top of the budget. Set against the k_t run
      # of the same L on the questions that end near or past L
      rest="${arm#k_tf}"; total="${rest%%_*}"; score="${rest#*_}"; score="${score%_d}"
      demote=recover; case "$arm" in *_d) demote=discard ;; esac
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-budget 100000000 --oscar-refine-total $total --oscar-refine-score $score --oscar-refine-demote $demote --tag $name"
      FAST="DARTKV_REFINE_FLOOR=${FLOOR:-1024} $FAST" ;;
    kq[0-9]*)
      # kq<cap>_<score>[_lam<a[_b]>] (2026-12-09 22:00): the unit-price rule
      # with the signal's initial value of the paper (section 4.2: at the end
      # of the prefill the read of the prompt's last 64 positions, times 256),
      # i.e. DARTKV_REFINE_EVICT_PREFILL=64 as every c<W>_ group has it. The
      # kp groups carry no seeding: a token that was not read while decoding
      # starts at 0 and goes (4 -> 0, price 0) the moment the quota binds,
      # the problem statement included. Its own case because the kp one sets
      # EVICT afresh. Set against the kp group of the same cap and score:
      # fast_n30_kq4096_mass -> cot_aime_fast_n30_kq4096_mass
      rest="${arm#kq}"; cap="${rest%%_*}"; rest="${rest#*_}"
      lamv=""; case "$rest" in
        *_lam*) lamv="${rest#*_lam}"; score="${rest%%_lam*}" ;;
        *) score="$rest" ;;
      esac
      EVICT="DARTKV_REFINE_EVICT_CAP=$cap DARTKV_REFINE_PRICE=1 DARTKV_REFINE_EVICT_PREFILL=64 "
      case "$lamv" in "") ;; *) EVICT="${EVICT}DARTKV_REFINE_LAM=${lamv//_/\/} " ;; esac
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-score $score --tag $name" ;;
    kqn[0-9]*)
      # kqn<cap>_<span>_<score> (2026-12-09 22:00): kq with the neighbourhood
      # constraint (DARTKV_REFINE_EVICT_SPAN=<span>), against kq of the same
      # cap and score: fast_n30_kqn4096_45_mass -> cot_aime_fast_n30_kqn4096_45_mass
      rest="${arm#kqn}"; cap="${rest%%_*}"; rest="${rest#*_}"
      span="${rest%%_*}"; score="${rest#*_}"
      EVICT="DARTKV_REFINE_EVICT_CAP=$cap DARTKV_REFINE_PRICE=1 DARTKV_REFINE_EVICT_PREFILL=64 DARTKV_REFINE_EVICT_SPAN=$span "
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-score $score --tag $name" ;;
    kqg[0-9]*)
      # kqg<cap>_<score>[_lam<a[_b]>] (2026-12-10 08:45): kq with
      # DARTKV_REFINE_EVICT_GEN_FIRST=1. Under the unit-price rule the
      # prompt's tokens are then demoted but never dropped while a
      # generated token is left. On AIME the rule had dropped 80% of the
      # prompt's middle by the end of an item (cap 4,096), and the groups
      # that keep the prompt (FIFO) answer 5 more of the 30 than the window
      # and the SnapKV rule, which drop it. Says whether that is why the
      # rule trails FIFO at the same quota. Against kq of the same cap and
      # score: fast_n30_kqg4096_mass -> cot_aime_fast_n30_kqg4096_mass
      rest="${arm#kqg}"; cap="${rest%%_*}"; rest="${rest#*_}"
      lamv=""; case "$rest" in
        *_lam*) lamv="${rest#*_lam}"; score="${rest%%_lam*}" ;;
        *) score="$rest" ;;
      esac
      EVICT="DARTKV_REFINE_EVICT_CAP=$cap DARTKV_REFINE_PRICE=1 DARTKV_REFINE_EVICT_PREFILL=64 DARTKV_REFINE_EVICT_GEN_FIRST=1 "
      case "$lamv" in "") ;; *) EVICT="${EVICT}DARTKV_REFINE_LAM=${lamv//_/\/} " ;; esac
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-score $score --tag $name" ;;
    kpn[0-9]*)
      # kpn<cap>_<span>_<score> (2026-12-09 21:10): the unit-price rule with
      # the neighbourhood constraint (DARTKV_REFINE_EVICT_SPAN=<span>), the
      # paper side's optional arm against "why not keep contiguous spans":
      # a token is priced by the hottest token within <span> on both sides,
      # so the neighbourhood of what is read stays with it. Its own case
      # because the kp one sets EVICT afresh and would drop a s<span>_ prefix.
      # Set against the kp group of the same cap and score:
      # fast_n30_kpn4096_45_mass -> cot_aime_fast_n30_kpn4096_45_mass
      rest="${arm#kpn}"; cap="${rest%%_*}"; rest="${rest#*_}"
      span="${rest%%_*}"; score="${rest#*_}"
      EVICT="DARTKV_REFINE_EVICT_CAP=$cap DARTKV_REFINE_PRICE=1 DARTKV_REFINE_EVICT_SPAN=$span "
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-score $score --tag $name" ;;
    kp[0-9]*)
      # kp<cap>_<score>[_lam<a[_b]>] (2026-12-08, E2's lambda grid + E3 方案 B):
      # the unit-price rule (refine_keep=price, paper draft 3 section 4.3,
      # code 2026-12-06). The quota is <cap> read as 2-bit-token units
      # (DARTKV_REFINE_EVICT_CAP, the same C as c<W>_); a K@4 copy costs lam
      # units and the demotion of a token with signal s costs lam*s against
      # s/2 for dropping it, so lam must stay under 1/3 or the 2-bit tier
      # never fills (the code's own constraint, oscar_refine.py). lam
      # defaults to 1/6; variants carry lam<a[_b]> after the score:
      # fast_n30_kp4096_mass_lam1_4 -> DARTKV_REFINE_LAM=1/4. The E2 grid
      # runs with COT_TASK=aime COT_N=30 (the queued kp4096/kp2048 pairs of
      # 12-08 are its lam=1/6 points, queued by hand into the manifest).
      # Entry point (2026-12-09): run_bench.py's --oscar-refine-keep choices
      # have no "price", so these groups pass topb and DARTKV_REFINE_PRICE=1,
      # which oscar_refine.py turns into the unit-price rule; drop the
      # variable once the choice is in run_bench.py.
      rest="${arm#kp}"; cap="${rest%%_*}"; rest="${rest#*_}"
      lamv=""; case "$rest" in
        *_lam*) lamv="${rest#*_lam}"; score="${rest%%_lam*}" ;;
        *) score="$rest" ;;
      esac
      EVICT="DARTKV_REFINE_EVICT_CAP=$cap DARTKV_REFINE_PRICE=1 "
      case "$lamv" in "") ;; *) EVICT="${EVICT}DARTKV_REFINE_LAM=${lamv//_/\/} " ;; esac
      cmd="$base $lite --oscar-refine-keep topb --oscar-refine-score mass --tag $name" ;;
    *) echo "unknown arm $arm" >&2; continue ;;
  esac
  cmd="$cmd${MX:+ $MX}"                    # set by mn64k_/mn32k_
  if [ "${DRY:-0}" = 1 ]; then echo "$name: $ENVV $HOT$EVICT$FAST$cmd"; continue; fi
  "$PY" - "$GPU" "$name" "$ENVV $HOT$EVICT$FAST$cmd" <<'PYEOF'
import json, os, pathlib, sys
gpu, name, cmd = sys.argv[1], sys.argv[2], " ".join(sys.argv[3].split())
path = pathlib.Path("configs/gpu_watchdog.json")
m = json.loads(path.read_text())
if any(t["name"] == name for t in m["tasks"]):
    print(f"  {name}: already in the manifest")
else:
    m["tasks"].append({"name": name, "gpu": int(gpu), "command": cmd,
                       "log": f"logs/{name}.log",
                       "done": f"results/a_phase/.done_{name}"})
    tmp = path.with_suffix(".json.tmp")      # the watchdog re-reads the file
    tmp.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)                    # swap it in whole
    print(f"  queued {name} on GPU{gpu}")
PYEOF
done
