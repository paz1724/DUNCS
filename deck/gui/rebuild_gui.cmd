@echo off
REM Refresh the GUI data after deck/eval_150.py produces a new eval_150_traces.npz.
REM The DoA Explorer (deck/explorer, Task 63) reads the bench through its runner, so it needs no build;
REM this step only repacks the JSON that deck/check_hard_seed.py and deck/ml_refine_hard_seed.py read.
REM Also re-export the algorithm blocks when deck/build_algo_deck.py changed: python deck\explorer\export_blocks.py
REM (the system Python: the deck builder imports python-pptx, which .venv does not have)
cd /d "%~dp0..\.."
echo packing traces + table + CRLB into JSON...
".venv\Scripts\python.exe" deck\export_gui_data.py || goto :err
echo.
echo Done. Open the explorer with: python deck\gui\open_gui.py
exit /b 0
:err
echo.
echo FAILED - see the message above.
exit /b 1
