// AndyBot, a UCI chess engine. Copyright (C) 2026 Hyeonung Cho.
//
// AndyBot is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
// License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
// later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
// implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
// (the LICENSE file) for details. Credits to the engines AndyBot builds on are in README.md.
//
// Some of the default values below are Berserk 13's tuned parameters, Copyright (C) 2024 Jay Honnold,
// licensed under the GNU General Public License version 3 or later.

// Tunables of the main search (search.inc). The null-move (NMP_*), futility (FUT_*), quiet-pruning (PR_*),
// singular-extension (SE_*) and history-bonus (HB_*) numbers are AndyBot's own; the others started from Berserk 13's
// values for the same rules. Most of them, and the time-management numbers, have since been re-tuned for AndyBot.
#ifndef ANDYBOT_T_RFP_DEPTH
#define ANDYBOT_T_RFP_DEPTH 69
#endif
#ifndef ANDYBOT_T_RFP_IMPROVING
#define ANDYBOT_T_RFP_IMPROVING 108
#endif
#ifndef ANDYBOT_T_RFP_HIST  // reverse futility only when the table move's history is above this
#define ANDYBOT_T_RFP_HIST 11356
#endif
#ifndef ANDYBOT_T_RAZOR
#define ANDYBOT_T_RAZOR 218
#endif
#ifndef ANDYBOT_T_NMP_DEPTH_X1024
#define ANDYBOT_T_NMP_DEPTH_X1024 439
#endif
#ifndef ANDYBOT_T_NMP_MARGIN      // null move needs eval >= beta + this
#define ANDYBOT_T_NMP_MARGIN 29
#endif
#ifndef ANDYBOT_T_NMP_EVAL_X1024  // reduction per point of eval above beta, in 1/1024 ply (capped by NMP_EVAL_CAP)
#define ANDYBOT_T_NMP_EVAL_X1024 3
#endif
#ifndef ANDYBOT_T_PR_DEPTH  // quiet pruning applies below this reduced depth
#define ANDYBOT_T_PR_DEPTH 8
#endif
#ifndef ANDYBOT_T_PR_HIST_DIV  // move history counts as history / this points in the reach estimate
#define ANDYBOT_T_PR_HIST_DIV 109
#endif
#ifndef ANDYBOT_T_PR_SEEQ  // a quiet may lose this much material per ply of reduced depth
#define ANDYBOT_T_PR_SEEQ 129
#endif
#ifndef ANDYBOT_T_PR_CAPH_DIV  // capture history / this shifts the material a capture may lose
#define ANDYBOT_T_PR_CAPH_DIV 66
#endif
#ifndef ANDYBOT_T_NMP_R0  // null-move reduction at depth 0, in 1/1024 ply
#define ANDYBOT_T_NMP_R0 3984
#endif
#ifndef ANDYBOT_T_NMP_EVAL_CAP  // most the eval term may add to the null-move reduction, in 1/1024 ply
#define ANDYBOT_T_NMP_EVAL_CAP 4406
#endif
#ifndef ANDYBOT_T_SE_GAIN  // extra extension per point the alternatives fall short, in 1/1024 ply
#define ANDYBOT_T_SE_GAIN 46
#endif
#ifndef ANDYBOT_T_SE_NEG_DIV  // points past the bar that deepen the cut of a non-singular table move by a ply
#define ANDYBOT_T_SE_NEG_DIV 6
#endif
#ifndef ANDYBOT_T_SE_PROBE_X64  // depth of the singular probe as a share of (depth - 1), x64
#define ANDYBOT_T_SE_PROBE_X64 25
#endif
#ifndef ANDYBOT_T_HB_MAX  // largest history bonus
#define ANDYBOT_T_HB_MAX 1819
#endif
#ifndef ANDYBOT_T_HB_LIN  // history bonus per ply of depth
#define ANDYBOT_T_HB_LIN 184
#endif
#ifndef ANDYBOT_T_PROBCUT
#define ANDYBOT_T_PROBCUT 170
#endif
#ifndef ANDYBOT_T_FUT_BASE
#define ANDYBOT_T_FUT_BASE 82
#endif
#ifndef ANDYBOT_T_FUT_SLOPE
#define ANDYBOT_T_FUT_SLOPE 66
#endif
#ifndef ANDYBOT_T_SEEC_X100
#define ANDYBOT_T_SEEC_X100 8858
#endif
#ifndef ANDYBOT_T_SE_BETA_X64
#define ANDYBOT_T_SE_BETA_X64 56
#endif
#ifndef ANDYBOT_T_LMR_HIST
#define ANDYBOT_T_LMR_HIST 7914
#endif
#ifndef ANDYBOT_T_LMR_DIV_X10000
#define ANDYBOT_T_LMR_DIV_X10000 20705
#endif
#ifndef ANDYBOT_T_LMR_BASE_X10000
#define ANDYBOT_T_LMR_BASE_X10000 2363
#endif
#ifndef ANDYBOT_T_LMP_NONIMP_X10000
#define ANDYBOT_T_LMP_NONIMP_X10000 3762
#endif
#ifndef ANDYBOT_T_LMP_IMP_X10000
#define ANDYBOT_T_LMP_IMP_X10000 9693
#endif
#ifndef ANDYBOT_T_LMR_DEEPER
#define ANDYBOT_T_LMR_DEEPER 70
#endif
#ifndef ANDYBOT_T_QS_FUT
#define ANDYBOT_T_QS_FUT 67
#endif
#ifndef ANDYBOT_T_TM_ALLOC_X10000
#define ANDYBOT_T_TM_ALLOC_X10000 591
#endif
#ifndef ANDYBOT_T_TM_NODE_X10000
#define ANDYBOT_T_TM_NODE_X10000 22297
#endif
#ifndef ANDYBOT_T_TM_STAB_X10000
#define ANDYBOT_T_TM_STAB_X10000 12959
#endif
// AS_DIV: the aspiration window's starting half-width grows by expected score^2 / AS_DIV.
#ifndef ANDYBOT_T_AS_DIV
#define ANDYBOT_T_AS_DIV 10252
#endif
#define TP(NAME) (ANDYBOT_T_##NAME)
