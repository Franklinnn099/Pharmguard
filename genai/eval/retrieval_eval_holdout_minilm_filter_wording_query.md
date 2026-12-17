# Retrieval eval retrieval_eval_holdout.yaml (12 cases, rules sha 2cf2618e8d1d, role filter on)

recall@3 / recall@5 per case (share of expected rules found). Top-5 ids in brackets.

| case | expect | minilm_base |
|---|---|---|
| h_c_theft_abandoned_counter | R01,R02 | 0.00 / 0.50 [R08 R14 R11 R02 R09] |
| h_c_theft_repeated_bag | R01,R02 | 0.50 / 1.00 [R01 R09 R19 R12 R02] |
| h_c_theft_behind_counter_drawer | R13,R14 | 0.50 / 1.00 [R11 R02 R14 R13 R07] |
| h_c_susp_loitering | R08 | 1.00 / 1.00 [R08 R18 R07 R14 R12] |
| h_c_susp_cabinet_then_pocket | R13 | 1.00 / 1.00 [R11 R13 R14 R07 R12] |
| h_c_normal_pay_and_leave | R18 | 0.00 / 0.00 [R02 R14 R01 R11 R19] |
| h_c_normal_browse_return_buy | R18 | 0.00 / 1.00 [R08 R02 R01 R18 R14] |
| h_c_normal_pocket_after_paying | R19 | 0.00 / 1.00 [R02 R14 R01 R19 R11] |
| h_s_theft_pocket_after_shelf | R16 | 1.00 / 1.00 [R16 R20 R22 R15 R17] |
| h_s_theft_drawer_bag | R22,R16 | 1.00 / 1.00 [R22 R16 R17 R20 R15] |
| h_s_susp_drawer_no_customer | R22 | 1.00 / 1.00 [R22 R17 R15 R16 R20] |
| h_s_normal_restock_cabinet | R20 | 1.00 / 1.00 [R20 R16 R22 R15 R17] |
| **overall** | | **0.58 / 0.88** |

R18/R19 (the normal customer rules) retrieved on the 3 cases that expect one of them (any of the two in top-k):

- minilm_base: top-3 0/3, top-5 3/3
