# PharmaGuard knowledge base: pharmacy theft rules (DRAFT v0.1, not approved)

Status: draft for Franklin's approval, 17 Dec 2026. Not in the repo.
Format: one rule per `## ` heading, so each rule is one retrieval chunk.
Fields: id, category, applies_to (customer / staff / any), zones (pipeline zone types, empty = no zone filter), leans (theft / suspicious / normal), rule, sources (keys in the Sources list at the end).
"leans" is a hint for the VLM, not a verdict. No single rule decides a clip on its own.

## R01 Concealment of an unpaid item
- id: R01
- category: concealment
- applies_to: customer
- zones: shelf
- leans: theft
- rule: A customer takes an unpaid item from a shelf and moves it out of view (a hand to a pocket, or puts a hand in a bag) into a pocket, a personal bag, their clothing, or a pram or pushchair, instead of carrying it openly or placing it in a store basket.
- sources: S4 (sections 3.1.4, 3.3.3), S3 (p. 8), S5 (techniques)

## R02 Leaving without paying
- id: R02
- category: exit_behaviour
- applies_to: customer
- zones: shelf, exit
- leans: theft
- rule: A customer who picked up or concealed an item walks to the exit without stopping at the counter, or walks past the counter without any payment exchange, and leaves (left through the exit).
- sources: S1 (press release on the drugstore study: shoplifters "left without paying" and "bypassed the check-out line"), S3 (p. 14: exits reachable without passing the checkout)

## R03 Opening or tampering with packaging
- id: R03
- category: concealment
- applies_to: customer
- zones: shelf
- leans: suspicious (theft if the product is then pocketed or the empty pack is left on the shelf)
- rule: A customer opens a product box or blister pack on the shop floor, removes the contents, or puts an empty or opened package back on the shelf.
- sources: S3 (p. 8: "tampering with packaging"; p. 14: offender quote on getting into packages quickly)

## R04 Passing an item to a companion
- id: R04
- category: concealment
- applies_to: customer
- zones: shelf, exit
- leans: theft (if the companion conceals it or leaves without paying)
- rule: One person picks up an item and hands it to a companion, who hides it or walks out with it, so the person seen taking the item is not the one who carries it out.
- sources: S4 (section 3.3.3: "give an item to their accomplice"; section 2.3: lookouts in organised groups)

## R05 Sweeping many units of one product
- id: R05
- category: bulk_taking
- applies_to: customer
- zones: shelf
- leans: suspicious (theft if the goods are concealed or not paid for)
- rule: A customer takes several units of the same product at once, or clears a shelf section, especially small high-value lines such as pain relievers, cold and flu remedies, infant formula, or health and beauty items.
- sources: S3 (p. 32: "removing multiple items of the same type from a particular shelf"; p. 11: OTC analgesics, decongestants, health and beauty, infant formula), S5 (display cartons let bulk amounts be stolen)

## R06 Watching staff and cameras instead of shopping
- id: R06
- category: gaze
- applies_to: customer
- zones:
- leans: suspicious
- rule: A customer repeatedly looks towards staff, the counter or cameras, or looks around for other customers, especially just before picking up an item, and spends more attention on who is watching than on the products.
- sources: S4 (section 3.4.1), S5 (signs), S6 (signs)

## R07 Using blind spots and waiting for the moment
- id: R07
- category: timing
- applies_to: customer
- zones: shelf
- leans: suspicious
- rule: A customer moves to a spot the staff cannot see and stays there for more than a few seconds, waits until other customers move away, or picks up an item only when the pharmacist or attendant has their back turned.
- sources: S4 (section 3.4.2: out of view for over 5 seconds, back turned, waiting for customers to move away), S9 (pre-crime behaviour: watching to go unnoticed and choosing the moment)

## R08 Loitering and pacing at one shelf
- id: R08
- category: dwell
- applies_to: customer
- zones: shelf
- leans: suspicious (only together with other cues; see R18)
- rule: A customer stays in one zone well beyond a normal browse (security experts in one study used about 30 seconds for shop interiors) without choosing or paying, or paces back and forth to the same shelf before picking an item.
- sources: S7 (loitering defined as presence beyond a time threshold, about 30 s for shop interiors), S4 (section 3.4.2: pacing back and forth)

## R09 Handling items with no buying interest
- id: R09
- category: handling
- applies_to: customer
- zones: shelf
- leans: suspicious
- rule: A customer picks up and puts down items without real interest in them, and turns away offers of help from staff, rather than asking about or choosing a product.
- sources: S5 (signs), S6 (signs)

## R10 Group distraction
- id: R10
- category: distraction
- applies_to: customer
- zones: counter, shelf
- leans: suspicious
- rule: People arrive together and split up; one draws staff attention at the counter (an argument, a complaint, a long question, a fake medical emergency) while another is at the shelves or near the dispensary out of staff view.
- sources: S5 (techniques: groups where one steals while others distract; false medical emergency; complaints or questions), S6 (group with one or two causing a scene)

## R11 Sending staff away
- id: R11
- category: distraction
- applies_to: customer
- zones: staff_area, controlled_cabinet
- leans: suspicious
- rule: A lone customer asks the attendant to leave the counter or the controlled drug cabinet (to check stock or fetch something from the back), and while the staff member is away the customer goes behind the counter or reaches towards the cabinet.
- sources: S5 (techniques: lone offenders ask staff to check for stock, then take items while the floor is empty)

## R12 Consuming or opening goods in store
- id: R12
- category: concealment
- applies_to: customer
- zones: shelf
- leans: theft (if not paid for at the counter)
- rule: A customer, or a child with them, opens and eats, drinks or uses a product from the shelf in the store and leaves without paying for it. A child may also be used to carry or hold items.
- sources: S1 (press release on the drugstore study: shoppers took sweets for their children; children used as cover)

## R13 Customer entering the dispensary or behind the counter
- id: R13
- category: dispensary_access
- applies_to: customer
- zones: staff_area
- leans: suspicious (theft if they take stock and leave)
- rule: A person who is not staff goes behind the counter or into the dispensary, where medicines, and controlled drugs in particular, are kept for the pharmacist only.
- sources: S12 (section 4.2: controlled drug storage accessible only to the registered pharmacist or someone they authorise), S11 (controlled substances locked away or dispersed in stock to obstruct theft)

## R14 Reaching over an unattended counter
- id: R14
- category: dispensary_access
- applies_to: customer
- zones: counter
- leans: suspicious
- rule: A customer lingers at the counter while no staff member is there, or leans over or reaches across the counter towards stock, the till or the dispensary shelves.
- sources: S7 (alert for an unattended cash desk with someone loitering near it, about 5 s threshold), S4 (section 3.4.2: acting while staff cannot see)

## R15 Controlled drug cabinet opened with no dispensing
- id: R15
- category: staff_insider
- applies_to: staff
- zones: controlled_cabinet
- leans: suspicious
- rule: The controlled drug cabinet or safe is opened and items are removed with no prescription, patient or dispensing activity in view, especially when the person is alone in the dispensary or it happens outside normal routine.
- sources: S12 (section 4.2: locked metal cabinet, access limited to the authorised pharmacist), S10 (camera surveillance advised where diversion risk is high; access to controlled stock should be recorded; independent witness for waste)

## R16 Staff putting stock into personal belongings
- id: R16
- category: staff_insider
- applies_to: staff
- zones: staff_area, shelf, counter
- leans: theft
- rule: A staff member puts stock into their own pocket, bag or personal area instead of onto a shelf, into a basket, or into a bag for a paying customer.
- sources: PARTIAL. S3 (p. 7: employee theft usually thought to cause more losses than shoplifting) supports the risk, but no source I read describes this exact action. Franklin's call.

## R17 Sweethearting at the counter
- id: R17
- category: staff_insider
- applies_to: staff
- zones: counter
- leans: suspicious
- rule: A staff member hands goods to a customer they appear to know with no visible payment or scan, or moves an item around the scanner so it is not charged.
- sources: S13 (sweethearting: staff give friends goods that never appear on the bill; cashier slides a product around the scanner)

## R18 Normal: long browsing that ends in a purchase
- id: R18
- category: benign_lookalike
- applies_to: customer
- zones: shelf, counter
- leans: normal
- rule: A customer spends a long time reading labels or comparing products, then puts items back on the shelf (put items back) or carries them openly to the counter and pays (paid at the counter). Long dwell time on its own is not theft.
- sources: PARTIAL. S8 (normal and anomalous behaviour are often hard to tell apart; normal clips include hard negatives), S7 (loitering is only a time threshold, not proof). The specific behaviour is Franklin's call.

## R19 Normal: bags, coats and pockets without concealment
- id: R19
- category: benign_lookalike
- applies_to: customer
- zones:
- leans: normal
- rule: A customer carries a bag, wears a heavy coat, or puts their own phone, wallet or receipt in a pocket, or puts goods in their bag only after paying at the counter (a hand in a bag after paying). Carrying something that could hide goods is not a sign on its own.
- sources: S6 (a foil-lined bag "is not a sign on its own"), S2 (behaviour, not appearance, should drive selection). Putting goods away after paying: no source yet, Franklin's call.

## R20 Normal: staff working in the dispensary
- id: R20
- category: benign_lookalike
- applies_to: staff
- zones: staff_area, shelf, counter
- leans: normal
- rule: Staff behind the counter or in the dispensary pick, count, restock or move stock between shelves (restocking, putting items back on the shelf), or open the controlled drug cabinet while serving a customer or filling a prescription. This is their job.
- sources: PARTIAL. S12 (authorised pharmacist access to controlled drug storage is expected). The rest is Franklin's call.

## R22 Staff taking cash from the cash drawer
- id: R22
- category: staff_insider
- applies_to: staff
- zones: cash_drawer
- leans: suspicious (theft if the cash goes into a pocket or bag)
- rule: A staff member opens the cash drawer and takes cash out with no sale, refund or change being given, especially if the cash then goes into their pocket or bag.
- sources: no source yet (DRAFT, Franklin's call)

---

# Sources

- S1: Dabney, D. A., Hollinger, R. C., & Dugan, L. (2004). Who actually steals? A study of covertly observed shoplifters. Justice Quarterly, 21(4), 693-728. Read: abstract (https://ojp.gov/ncjrs/virtual-library/abstracts/who-actually-steals-study-covertly-observed-shoplifters) and University of Florida press release (https://archive.news.ufl.edu/articles/2005/08/study-shows-shoplifters-more-readily-identified-by-behavior-not-race.html). Setting: one suburban drug store, 1,365 shoppers on CCTV.
- S2: Dabney, D. A., Dugan, L., Topalli, V., & Hollinger, R. C. (2006). The impact of implicit stereotyping on offender profiling: Unexpected results from an observational study of shoplifting. Criminal Justice and Behavior, 33(5), 646-674. Read: abstract (https://ojp.gov/ncjrs/virtual-library/abstracts/impact-implicit-stereotyping-offender-profiling-unexpected-results).
- S3: Clarke, R. V., & Petrossian, G. (2013). Shoplifting (2nd ed.). Problem-Specific Guides Series No. 11. Center for Problem-Oriented Policing. https://popcenter.asu.edu/sites/default/files/shoplifting_2nd_ed.pdf. Read: full text.
- S4: Reid, S., Coleman, S., Vance, P., Kerr, D., & O'Neill, S. (2021). Using social signals to predict shoplifting: A transparent approach to a sensitive activity analysis problem. Sensors, 21(20), 6812. https://doi.org/10.3390/s21206812 (open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC8541608). Read: full text. Uses UCF-Crime shoplifting clips.
- S5: National Business Crime Centre (n.d.). Theft from shops (Crime Prevention Series). https://nbcc.police.uk/images/crime-prevention/pdfs/theft-from-shops-crime-prevention.pdf. Read: full text. UK police guidance.
- S6: Avon and Somerset Police (n.d.). Spot a shoplifter. https://www.avonandsomerset.police.uk/crime-prevention-advice/secure-your-business/spot-a-shoplifter/. Read: full page. UK police guidance.
- S7: Arroyo, R., Yebes, J. J., Bergasa, L. M., Daza, I. G., & Almazan, J. (2015). Expert video-surveillance system for real-time detection of suspicious behaviors in shopping malls. Expert Systems with Applications, 42(21), 7991-8005. https://doi.org/10.1016/j.eswa.2015.06.016 (postprint: https://core.ac.uk/download/328034809.pdf). Read: postprint.
- S8: Sultani, W., Chen, C., & Shah, M. (2018). Real-world anomaly detection in surveillance videos. CVPR 2018, 6479-6488. https://openaccess.thecvf.com/content_cvpr_2018/papers/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.pdf. Read: full text. UCF-Crime dataset, Shoplifting is one of 13 classes.
- S9: Martinez-Mascorro, G. A., Abreu-Pederzini, J. R., Ortiz-Bayliss, J. C., & Terashima-Marin, H. (2020). Suspicious behavior detection on shoplifting cases for crime prevention by using 3D convolutional neural networks. arXiv:2005.02142. https://arxiv.org/abs/2005.02142. Read: full text. Also published in Computation 9(2):24 (2021), not checked.
- S10: Brummond, P. W., et al. (2017). ASHP guidelines on preventing diversion of controlled substances. American Journal of Health-System Pharmacy, 74(5), 325-348. https://doi.org/10.2146/ajhp160919. Read: full text of a copy hosted at https://integratedcare.dc.gov/wp-content/uploads/2021/07/preventing-diversion-of-controlled-substances_ASHP.pdf (copy does not print its edition). Newer edition: Clark, J., et al. (2022), AJHP 79(24), 2279-2306, https://doi.org/10.1093/ajhp/zxac246 (not read). Hospital focus.
- S11: U.S. Code of Federal Regulations, 21 CFR 1301.75(b), Physical security controls for practitioners. https://www.law.cornell.edu/cfr/text/21/1301.75. Read: paragraph (b).
- S12: Food and Drugs Authority, Ghana (2020). Guidelines for the Sale, Supply and Use of Controlled Substances. FDA/DRI/TSA/GL-SSCS/2020/07, effective 1 Jan 2021. https://fdaghana.gov.gh/final-guidelines-for-the-sale-supply-and-use-of-controlled-drugs-4. Read: web page, section 4.2.
- S13: Brady, M. K., Voorhees, C. M., & Brusco, M. J. (2012). Service sweethearting: Its antecedents and customer consequences. Journal of Marketing, 76(2), 81-98. Read: press release (https://www.eurekalert.org/news-releases/862682) and citation from first author's CV. Full paper not read.
