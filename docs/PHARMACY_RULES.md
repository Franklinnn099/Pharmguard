# PharmaGuard pharmacy rules: what they do, what the camera must see, and how to stage them

Branch `feat/pharmacy-rules` (2026-12-02). Engineering details: `TECHNICAL_DECISIONS.md` §25. Every setting below is
in `configs/demo_shelf.yaml` (sections `pharmacy:` and `scene:`), each with a comment. Every alert is **for staff
review**: it describes what the camera saw and never says theft or intent.

All rules are checked on **scripted skeletons only** (342 automated tests, including a normal day that must raise
nothing). **None has been checked on real footage yet.** False-alarm and miss rates are unknown until you stage them
(section 5).

---

## 1. The rules

**Roles.** A person seen only behind the counter (staff area) for **3 s** becomes **staff**. Anyone first seen anywhere
else is a **customer**, even if they later walk behind the counter. Labels: `ID #3 staff`, `person #3 · customer`.
"staff?" means "behind the counter, not yet 3 s".

**Transactions** (information only, never an alert). A customer at the counter and a staff member's hands meet over
the counter (**HANDOVER**). The staff hand goes into the cash drawer within 20 s (**PAYMENT**). Optionally, the staff
hand comes back to the counter within 15 s (**CHANGE**). The customer is then **PAID**. A green "TRANSACTION" strip
shows on the laptop view while a sale is in progress.

| # | Rule | Level | Needs the camera to see |
|---|---|---|---|
| C1 | **Exit without paying**: shelf → bag/pocket, then the exit, with no completed sale since | REVIEW | Shelf, the customer's hands and bag/hips, the exit |
| C2 | **Grab and conceal** (existing): shelf → bag/pocket. **Not** raised for an item taken before a completed sale (2 min grace); a new shelf touch after paying re-arms it | REVIEW → ALARM | Shelf, hands, bag or hips |
| C3 | **Customer in the staff area** for 1 s | ALARM | The staff area and the customer's body |
| C4 | **Customer hand in the cash drawer** | ALARM | The drawer and the customer's wrist |
| C5 | **Customer hand in the controlled cabinet** | ALARM | The cabinet and the customer's wrist (not just in front of their body) |
| C6 | **Loitering**: 5 min at the shelves with no counter visit | REVIEW | Shelves and counter |
| C7 | **Crouching at a shelf**: hips dropped to the knees for 2 s | REVIEW | Hips **and knees** |
| C8 | **Same shelf touched 3 times** in 2 min, no counter visit | **off** | Shelf, hands |
| S1 | **Drawer → bag**: staff hand from the drawer into a handbag/backpack within 3 s, no sale in progress | ALARM | Drawer, staff hands, the bag |
| S2 | **Drawer → pocket**: same, to the hip (elbow visible and bent, held 0.6 s) | REVIEW | Drawer, staff hips **and elbows** |
| S3 | **Drawer opened with no customer at the counter** | REVIEW | Drawer and counter |
| S4 | **Cabinet → bag or pocket** within 3 s | ALARM | Cabinet, staff hands, bag or hips |
| S5 | **Handover with no drawer step** (possible sweethearting) | **off** | Counter and drawer |
| A1 | **No staff behind the counter** while customers are in view, for 60 s | REVIEW | The whole staff area |
| A2 | **Bag in the staff area** for 5 s (bags carried by customers are ignored) | REVIEW | Staff area floor and shelves |
| A3 | **More than 2 people in the staff area** for 1 s | ALARM | The whole staff area |
| X1 | **Camera tampering**: picture dark, blank, blurred, moved or pointed elsewhere for 3 s | ALARM | The camera's own picture |
| X2 | **After hours**: anyone in view outside `opening_hours` (staff: 30 min grace) | ALARM, **only once hours are set** | Anyone |
| X3 | **Knife** near a hand, 3 times in 1.5 s | **off** (costs ~2 fps) | A clear view of the hand |
| X4 | **Person on the floor** for 10 s | ALARM | The floor |

Each rule fires once per person. The same rule can fire again for the same person after 2 minutes. Levels can be
changed to `off`, `REVIEW` or `ALARM` in the config file.

## 2. Zones to draw (phone zone editor: `http://127.0.0.1:8000/zones/phone1`)

Pick the type from the dropdown before **Add zone**. Up to 12 zones.

- **Shelf**: the front of each shelf where hands reach in.
- **Counter**: the counter top **plus** the floor where customers stand at it. Hands meeting here count as a handover.
- **Staff area**: where staff bodies appear in the picture behind the counter (draw it big; a person counts as "in"
  it when 40 % of their box is inside).
- **Cash drawer**: a tight box around the drawer or till, where the hand goes in.
- **Controlled cabinet**: the cabinet door or front.
- **Exit**: the doorway, including the floor in front of it.

## 3. Recommended camera position (one camera for counter, drawer and exit)

- **High, at the customer-side end of the counter**, about 2–2.5 m up (for the demo: the iPhone on a shelf or stand
  at about 1.8 m), looking **diagonally across the counter** (about 45°), in **landscape**.
- From there the camera should see:
  - the counter from the side, so hands meeting over it are visible and not hidden behind a body;
  - the staff member's upper body, hands and, ideally, hips;
  - the drawer itself, not hidden by the counter edge;
  - the shelves and the door at the far side.
- **Avoid** looking straight at the staff member's back (drawer and hands hidden) or straight down (pose is poor from
  above).
- Keep the staff member's own bag out of view or away from the counter edge (see limits).
- Don't move the phone after drawing zones. If you must, redraw and **Save** the zones: tampering pauses for 10 s and
  takes the new view as its reference.

## 4. Known limits (be clear about these in a demo)

- **It cannot see money, pills or goods.** "Handover" means two hands met over the counter; "payment" means a staff
  hand went into the drawer zone. Nothing checks what changed hands.
- **Card and phone payments** never touch the drawer, so they never count as "paid". That doesn't cause alerts by
  itself (exit without paying needs a concealment first), but S5 (sweethearting) would flag every card sale, which is
  why it's off.
- **Identity loss.** If the tracker loses someone for more than 2 s (walking behind another person, leaving the frame),
  they come back as a new person: their role, "paid" status and sale are lost. A returning staff member re-qualifies
  after 3 s behind the counter. A staff member who walks in through the shop door is a customer.
- **One camera, flat 2D picture.** People overlapping in the picture are treated as touching. Found in testing: another
  customer's bag swinging over someone's hand right after they touched a shelf counts as *their* bag (the existing
  grab-and-conceal rule; left unchanged as instructed). Anything outside the frame is invisible: a staff member out of
  view triggers A1.
- **Body parts hidden** switch rules off quietly: hips behind the counter turn off the pocket checks (the overlay says
  "hips not visible"); knees out of view turn off crouching; the floor out of view turns off "person on the floor".
- **Bags**: only handbags, backpacks and suitcases are detected (not plastic bags or jacket pockets). A staff bag
  where a resting hand hangs counts as "hand already in the bag", so S1 can't see a new reach. Staff bags in view
  trigger A2.
- **Knife** is off: the small model mistakes phones and pens for knives, and the extra scans cost ~24 ms per frame.
- **After hours** uses this PC's clock and only works live, not on recorded video. With the lights off at night, the
  tampering rule will report a dark picture.
- **Tampering**: picking up or bumping the phone raises it; redrawing zones resets it.
- **Speed** (measured on this laptop, CPU): the new rules add about 3 ms per frame; total compute about 13–15 frames/s.
  The phone link usually limits it to about 7–9 frames/s.

## 5. Staging script (iPhone + laptop)

**Before you start**
1. Close the old PG windows and run `start_demo.bat` (this branch's code). To go back to the old demo code:
   `git checkout feat/phone-cameras`.
2. Props: a table as the **counter**, a box or shelf with items as the **shelf**, a shoebox with a lid at the staff
   side as the **cash drawer**, another box as the **controlled cabinet**, the room door as the **exit**, a handbag.
   You need **two people** for most rules: "Staff" and "Customer".
3. Place the iPhone as in section 3, scan the QR, and draw all six zone types. Watch on the laptop:
   `http://127.0.0.1:8000/monitor` or the dashboard **Phone cameras** tab (click the page once for sound).
4. Optional, to stage the slow rules quickly, edit `configs/demo_shelf.yaml`, restart `start_demo.bat`, and **change
   them back afterwards**:
   - `loiter_sec: 30`
   - `no_staff_sec: 15`
   - `opening_hours: "06:00-07:00"` (any window that excludes now)
   - `repeated_shelf_touches: REVIEW`

For each step: a **✓** row is what must happen, a **✗** row is what must NOT happen. Wait about 10 s between steps.

| # | Act it out | Expect |
|---|---|---|
| 0 | Staff stands behind the counter 5 s | ✓ label `staff`; nothing else |
| 1 | **Normal purchase.** Customer takes an item from the shelf, walks to the counter, hands it over; staff takes it; staff opens the drawer box; staff hands back change over the counter; customer walks out the door | ✓ green TRANSACTION strip, then customer label `PAID`; ✗ **no alert at all** |
| 2 | **Paid customer bags it.** As 1, but the customer puts the item into their handbag after paying | ✗ no alert |
| 3 | **Exit without paying.** Customer takes an item from the shelf and puts it into their handbag within 2 s, then walks out the door | ✓ grab-and-conceal REVIEW → ALARM; ✓ "EXIT WITHOUT A COMPLETED SALE" REVIEW at the door |
| 4 | **Browse and leave.** Customer touches the shelf twice, buys nothing, walks out | ✗ no alert |
| 5 | **Customer behind the counter.** Customer walks round behind the counter and stays 2 s | ✓ "CUSTOMER IN STAFF AREA" ALARM + siren |
| 6 | **Customer reaches into the drawer.** Customer leans over and puts a hand in the drawer box | ✓ "CUSTOMER HAND IN CASH DRAWER" ALARM |
| 7 | **Customer reaches into the cabinet.** Same, into the cabinet box | ✓ ALARM |
| 8 | **Drawer to bag.** No customer present. Staff opens the drawer box, takes something, puts the hand into a handbag within 2 s | ✓ "STAFF HAND: CASH DRAWER TO BAG" ALARM; ✓ "drawer opened with no customer" REVIEW; ✓ "BAG IN STAFF AREA" REVIEW if the handbag stands behind the counter for 5 s |
| 9 | **Drawer during a sale.** As 1 | ✗ no drawer alerts |
| 10 | **Drawer to pocket.** Staff hand from the drawer to their front trouser pocket, held 1 s (hips must be visible) | ✓ "CASH DRAWER TO POCKET" REVIEW |
| 11 | **Cabinet to bag.** Staff takes from the cabinet box into a handbag within 2 s | ✓ "CONTROLLED CABINET TO BAG" ALARM |
| 12 | **Bag behind the counter.** Put a handbag on the floor in the staff area, walk away | ✓ "BAG IN STAFF AREA" REVIEW after 5 s |
| 13 | **Crowded staff area.** Three people behind the counter | ✓ "TOO MANY PEOPLE IN STAFF AREA" ALARM |
| 14 | **No staff.** Staff leaves the picture; customer waits at the counter (15 s with the quick setting) | ✓ "NO STAFF BEHIND THE COUNTER" REVIEW |
| 15 | **Loitering.** Customer stays at the shelf (30 s with the quick setting), never goes to the counter | ✓ "LONG STAY AT SHELVES" REVIEW |
| 16 | **Crouching.** Customer squats at the bottom of the shelf for 3 s (knees in view) | ✓ "CROUCHING AT SHELF" REVIEW; ✗ a 1 s squat raises nothing |
| 17 | **Person on the floor.** Someone lies down in view for 12 s | ✓ "PERSON ON THE FLOOR" ALARM |
| 18 | **Cover the camera** with a hand for 5 s; then just wave past it | ✓ "CAMERA VIEW PROBLEM" ALARM (dark/blank); ✗ waving raises nothing |
| 19 | **Move the camera**: turn the phone to point elsewhere for 5 s | ✓ "CAMERA VIEW PROBLEM" ALARM (moved / pointed elsewhere) |
| 20 | **After hours** (quick setting `06:00-07:00`): anyone in view | ✓ "PERSON IN VIEW AFTER HOURS" ALARM |

After each run, open **Event review** on the dashboard: every event has a one-sentence reason and a clip. Note every
false alarm and every miss. Those numbers are the first real measurements of these rules.
