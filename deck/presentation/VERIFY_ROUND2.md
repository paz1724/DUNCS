# Round 2 for the verifier: only what changed

Deck: `C:/Users/Daniel/AppData/Local/Temp/claude/s/553319941875/scratchpad/pres/out/v.pptx` (216 slides). Text: `out/dump_v.txt`. Your round-1 version: `out/p.pptx`.
The rules of `VERIFY_BRIEF.md` still hold: read-only, CPU only, at most one script at a time, no commit.

Slides whose text or pictures changed: 35, 38, 45, 46, 55, 63, 89, 100, 121, 124, 125, 128, 129, 141, 142, 151, 156, 157, 158, 159, 160, 162, 164, 165, 168, 169, 171, 172.
(35 to 46, 142 and 165 changed only through new run times.)

1. Your 13 findings of round 1: for each one, FIXED or NOT FIXED, with the slide and the new words.
2. New content:
   - Slide 128, section 2.3: the picture of the whole decision tree. Compare every question and every end with the stored tree. Is the thick branch our scene's way?
   - Slide 141, section 2.6: the row "The best fixed pair", 6.48° with λ = 0.001 and p = 0.35. Is it the best pair of the scan? Is "practice scenes" the same scene set for all rows?
   - The missed shares in %, in every table: count them from the traces.
   - Slides 124, 151, 162, 164, 168, 171, 172: every sentence next to the tables.
   - Slide 157: the two weights are now written with a small w. In its legend, its plot and its equation alike? W with index m is another symbol: a search width.
   - Section 1.12: DoA-Swin's reading step now ends at the hand-over to block 3. Is anything missing between them?
3. Run times: they were measured again, one thread at high priority, on a computer that was still busy. Check only that every slide shows the values of
   `data/simulations/results/presentation_times.json`, and that sentences built on them (such as "13.8 ms", "the slowest", "takes longer") hold.
4. New mistakes that the fixes brought in.

Return: verdict, one table (item, verdict, slide, reason), at most 400 words. Details in your temp folder.
