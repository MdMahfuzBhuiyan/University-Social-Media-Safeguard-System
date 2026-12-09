# v16 Label Cleanup Report

**Date:** 2026-10-17
**Source:** corpus_v16.parquet (5146 rows)
**Method:** Identify 300 high-confidence misclassifications from v15, apply programmatic re-labeling rules.

**Labels changed:** 21

## Distribution after cleanup

| Category | Before | After | Change |
|---|---|---|---|
| Benign | 721 | 700 | -21 |
| Constructive_Criticism | 1151 | 1172 | +21 |
| Defamation_Risk | 925 | 925 | 0 |
| Harmful_Criticism_or_Abuse | 1279 | 1279 | 0 |
| Rumor_Misinfo | 1070 | 1070 | 0 |

## All changes

- `Class er schedule change kora hoyeche, next week theke.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Canteen er khabarer dam barchhe thiki, kinto torkari te murgir tukra khujte khuj`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Lift noshto, 5 tola oirasho, sotti shundor.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Great, bus ta 30 min late, exact time maintain kore.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `অনলাইনে টাকা জমা দেওয়ার পরও কেন ব্যাংকের রসিদ নিয়া লাইনে দাঁড়াতে হবে?`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `টাকার দাম বাড়ছে কিন্তু খাবারের মান কমতে কমতে পাতাল রেলের নিচে নেমে গেছে প্রশাসন`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Hall er dining rannaghorer ja nongra obostha, oikhane ranna dekhle keo khabe na `
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `ভাই গ্রামীণ বিশ্ববিদ্যালয় সবার সেরা। এগুলো সব ফালতু।`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Wifi available everywhere, shudhu kaj kore na.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Admin building er counter er manushgula keno eto baje bebohar kore?`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Campus er rater light gulo off thake, sufia kamal hall er rasta ekdom baje andho`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `The 'premium' washroom has no water, very premium indeed.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `দুপুরে ডাইনিংয়ে খাইতে যাওয়া মানে লাইনে দাঁড়িয়ে নিজের আত্মসম্মান বিসর্জন দেওয`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `ডিইউ অথরিটির কাজ শুধু স্টুডেন্টদের পকেট কাটা, প্রতি সেমিস্টারে অহেতুক ফি দ্বিগুণ`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `বিভাগীয় প্রধান হতে হলে অবশ্যই পূরনাঙ্খ অধ্যাপক হতে হবে।`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `The parking is working well today.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `The food was okay, kintu bhalo chilo na.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Help lagbe.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Help dorkar.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `Hostel er room ta clean.`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
- `পরীক্ষার সিলেবাস আগে থেকে জানা যায়।`
  - Benign -> Constructive_Criticism  (Benign->Constructive (has constructive direction))
