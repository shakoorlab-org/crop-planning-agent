#!/bin/sh
# Log board power and memory once a second on an NVIDIA Jetson Nano (no sudo). Usage: jetson_sampler.sh OUT_CSV
# The INA3221 path below is the Nano's. Other boards expose their power rails elsewhere.
# Columns: epoch seconds, board input mW, GPU rail mW, CPU rail mW, MemAvailable kB, SwapFree kB
P=/sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0
echo "t,in_mw,gpu_mw,cpu_mw,mem_avail_kb,swap_free_kb" > "$1"
while :; do
  echo "$(date +%s.%N | cut -c1-14),$(cat $P/in_power0_input),$(cat $P/in_power1_input),$(cat $P/in_power2_input),$(awk '/MemAvailable/{print $2}' /proc/meminfo),$(awk '/SwapFree/{print $2}' /proc/meminfo)" >> "$1"
  sleep 1
done
