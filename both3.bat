@echo off
rem Both boards: like four_good.bat on the long board, and finds a wider road by itself. Faster on the wide board, calmer in bends of the long one. 28.12 14:10
cd /d "%~dp0"
copy /y car_config_137.json car_config.json >nul
.venv\Scripts\python.exe race.py --method memory --max-speed 28 --seconds 60 --set use_auto_width=1 wide_faster=1.1 use_power_feed_forward=1 power_turn_extra=10 target_straight_cm_s=21 first_straight_cm_s=21 target_bend_cm_s=17 first_bend_cm_s=17 use_steady_speed=1 look_ahead_cm=14 feed_trim_start=-4 use_circle_learning=0 delay_s=0.40 lap_shortest_cm=99999 turning_margin=1 hold_speed_s=1 brake_cm_s2=15 turning_diameter_right_cm=16 turning_diameter_left_cm=35 use_planned_reverse=0
