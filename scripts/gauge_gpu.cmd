@echo off
rem How fast this PC runs complete-test plans, and with how many workers (scripts\gauge_workers.py):
rem     scripts\gauge_gpu.cmd                      the gauge plan, 1, 2, 4, ... workers
rem     scripts\gauge_gpu.cmd --workers 4,8,16     chosen counts
set "DAD_SCRIPT=scripts\gauge_workers.py"
call "%~dp0run_on_gpu.cmd" %*
