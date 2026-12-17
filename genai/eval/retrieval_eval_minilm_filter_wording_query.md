# Retrieval eval retrieval_eval.yaml (12 cases, rules sha 2cf2618e8d1d, role filter on)

recall@3 / recall@5 per case (share of expected rules found). Top-5 ids in brackets.

| case | expect | minilm_base |
|---|---|---|
| c_theft_pocket_exit | R01,R02 | 0.00 / 0.00 [R08 R14 R12 R11 R07] |
| c_theft_bag_unpaid | R01,R02 | 0.50 / 0.50 [R01 R08 R12 R09 R19] |
| c_susp_repeated_touches | R08,R09 | 0.50 / 0.50 [R08 R07 R14 R18 R11] |
| c_susp_behind_counter | R13 | 1.00 / 1.00 [R14 R08 R13 R11 R06] |
| c_susp_cabinet | R13,R11 | 1.00 / 1.00 [R11 R13 R14 R07 R03] |
| c_normal_return_and_pay | R18 | 0.00 / 0.00 [R02 R01 R08 R14 R11] |
| c_normal_bag_after_paying | R19 | 1.00 / 1.00 [R01 R19 R02 R14 R11] |
| c_susp_drawer | R14 | 1.00 / 1.00 [R14 R13 R11 R06 R02] |
| s_theft_drawer_pocket | R22,R16 | 1.00 / 1.00 [R22 R16 R17 R20 R15] |
| s_theft_cabinet_bag | R15,R16 | 1.00 / 1.00 [R15 R16 R20 R22 R17] |
| s_normal_restocking | R20 | 1.00 / 1.00 [R16 R22 R20 R17 R15] |
| s_susp_handover_no_payment | R17 | 1.00 / 1.00 [R22 R17 R20 R16 R15] |
| **overall** | | **0.75 / 0.75** |

R18/R19 (the normal customer rules) retrieved on the 2 cases that expect one of them (any of the two in top-k):

- minilm_base: top-3 1/2, top-5 1/2
