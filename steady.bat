@echo off
rem Steady speed: known power for each wheel angle, gentle corrections, learns the battery. New 27.12 17:50
cd /d "%~dp0"
copy /y car_config_137.json car_config.json >nul
.venv\Scripts\python.exe race.py --method memory --max-speed 28 --seconds 60 --set use_power_feed_forward=1 power_turn_extra=10 target_straight_cm_s=16 first_straight_cm_s=14 target_bend_cm_s=10 first_bend_cm_s=10 brake_cm_s2=15 turning_diameter_right_cm=21 turning_diameter_left_cm=35 use_planned_reverse=0
