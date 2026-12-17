# Retrieval eval (12 cases, rules sha fed45541c994)

recall@3 / recall@5 per case (share of expected rules found). Top-5 ids in brackets.

| case | expect | minilm_base | minilm_meta | bge_small_meta | bge_small_meta+qprefix |
|---|---|---|---|---|---|
| c_theft_pocket_exit | R01,R02 | 0.00 / 0.00 [R08 R11 R14 R12 R07] | 0.50 / 0.50 [R11 R02 R03 R16 R07] | 0.00 / 0.00 [R11 R03 R13 R08 R16] | 0.00 / 0.00 [R08 R11 R03 R16 R13] |
| c_theft_bag_unpaid | R01,R02 | 0.50 / 0.50 [R11 R08 R01 R12 R09] | 0.50 / 0.50 [R03 R01 R11 R12 R22] | 0.50 / 0.50 [R03 R01 R17 R11 R13] | 0.50 / 0.50 [R03 R01 R08 R11 R16] |
| c_susp_repeated_touches | R08,R09 | 0.50 / 0.50 [R08 R11 R07 R14 R18] | 0.50 / 0.50 [R08 R07 R11 R03 R12] | 0.50 / 0.50 [R08 R11 R03 R14 R13] | 0.50 / 0.50 [R08 R11 R03 R18 R14] |
| c_susp_behind_counter | R13 | 0.00 / 1.00 [R14 R11 R08 R13 R17] | 1.00 / 1.00 [R11 R07 R13 R14 R03] | 0.00 / 1.00 [R11 R14 R08 R13 R17] | 1.00 / 1.00 [R08 R11 R13 R14 R03] |
| c_susp_cabinet | R13,R15 | 1.00 / 1.00 [R13 R15 R20 R11 R14] | 1.00 / 1.00 [R15 R13 R11 R20 R07] | 1.00 / 1.00 [R15 R13 R20 R17 R14] | 1.00 / 1.00 [R15 R13 R17 R20 R14] |
| c_normal_return_and_pay | R18 | 0.00 / 0.00 [R11 R14 R08 R17 R12] | 0.00 / 0.00 [R11 R12 R05 R22 R14] | 0.00 / 0.00 [R17 R11 R08 R05 R14] | 0.00 / 0.00 [R08 R11 R05 R14 R17] |
| c_normal_bag_after_paying | R19 | 0.00 / 0.00 [R11 R14 R12 R17 R22] | 0.00 / 0.00 [R11 R22 R12 R05 R14] | 0.00 / 0.00 [R17 R11 R14 R05 R13] | 0.00 / 0.00 [R11 R17 R14 R05 R08] |
| c_susp_drawer | R14 | 1.00 / 1.00 [R22 R14 R17 R13 R11] | 0.00 / 1.00 [R22 R11 R13 R17 R14] | 0.00 / 1.00 [R22 R17 R13 R11 R14] | 0.00 / 1.00 [R22 R17 R13 R11 R14] |
| s_theft_drawer_pocket | R22,R16 | 1.00 / 1.00 [R22 R16 R17 R11 R02] | 1.00 / 1.00 [R22 R16 R17 R11 R13] | 1.00 / 1.00 [R22 R16 R17 R11 R13] | 1.00 / 1.00 [R22 R16 R17 R11 R13] |
| s_theft_cabinet_bag | R15,R16 | 1.00 / 1.00 [R15 R16 R20 R13 R22] | 1.00 / 1.00 [R15 R16 R22 R13 R11] | 1.00 / 1.00 [R15 R16 R22 R13 R20] | 1.00 / 1.00 [R15 R16 R22 R13 R20] |
| s_normal_restocking | R20 | 0.00 / 1.00 [R11 R16 R22 R08 R20] | 0.00 / 0.00 [R16 R22 R11 R17 R15] | 0.00 / 0.00 [R16 R11 R17 R22 R08] | 0.00 / 0.00 [R16 R11 R08 R17 R22] |
| s_susp_handover_no_payment | R17 | 0.00 / 1.00 [R02 R11 R22 R14 R17] | 0.00 / 1.00 [R22 R02 R11 R16 R17] | 1.00 / 1.00 [R17 R22 R11 R16 R02] | 1.00 / 1.00 [R17 R22 R11 R16 R02] |
| **overall** | | **0.42 / 0.67** | **0.46 / 0.62** | **0.42 / 0.58** | **0.50 / 0.58** |
