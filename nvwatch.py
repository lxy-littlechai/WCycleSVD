import time

from nvitop import Device, GpuProcess, NA, colored

print(colored(time.strftime('%a %b %d %H:%M:%S %Y'), color='red', attrs=('bold',)))

devices = Device.cuda.all()  # or `Device.all()` to use NVML ordinal instead
separator = False
max_sm_values = {}  # 用于存储每个进程的最大SM值和名称
max_power_usage = 0  # 用于存储最大功率
max_gpu_memory = 0  # 用于存储最大GPU内存
start_time = time.time()

while time.time() - start_time < 10:

    device = devices[2]
    # 更新最大功率
    current_power = device.power_usage()
    if current_power is not None and current_power > max_power_usage:
        max_power_usage = current_power
    current_gpu_memory = device.memory_used()
    if current_gpu_memory is not None and current_gpu_memory > max_gpu_memory:
        max_gpu_memory = current_gpu_memory
    processes = device.processes()  # type: Dict[int, GpuProcess]


    if len(processes) > 0:
        processes = GpuProcess.take_snapshots(processes.values(), failsafe=True)
        processes.sort(key=lambda process: (process.username, process.pid))

        print(colored(f'  - Processes ({len(processes)}):', color='blue', attrs=('bold',)))
        fmt = '    {pid:<5}  {username:<8} {cpu:>5}  {host_memory:>8} {time:>8}  {gpu_memory:>8}  {sm:>3}  {command:<}'.format
        print(colored(fmt(pid='PID', username='USERNAME',
                          cpu='CPU%', host_memory='HOST-MEM', time='TIME',
                          gpu_memory='GPU-MEM', sm='SM%',
                          command='COMMAND'),
                      attrs=('bold',)))
        # for snapshot in processes:
        #     # 更新每个进程的最大SM值和名称
        #     if snapshot.pid not in max_sm_values:
        #         max_sm_values[snapshot.pid] = (snapshot.username, snapshot.gpu_memory_human, snapshot.gpu_sm_utilization)
        #     else:
        #         max_sm_values[snapshot.pid] = (max_sm_values[snapshot.pid][0], 
        #                                         max(max_sm_values[snapshot.pid][1], snapshot.gpu_memory_human),
        #                                         max(max_sm_values[snapshot.pid][2], snapshot.gpu_sm_utilization))

        #     print(fmt(pid=snapshot.pid,
        #               username=snapshot.username[:7] + ('+' if len(snapshot.username) > 8 else snapshot.username[7:8]),
        #               cpu=snapshot.cpu_percent, host_memory=snapshot.host_memory_human,
        #               time=snapshot.running_time_human,
        #               gpu_memory=(snapshot.gpu_memory_human if snapshot.gpu_memory_human is not NA else 'WDDM:N/A'),
        #               sm=snapshot.gpu_sm_utilization,
        #               command=snapshot.command))
    else:
        print(colored('  - No Running Processes', attrs=('bold',)))

    if separator:
        print('-' * 120)
    separator = True


# 在程序结束后输出每个进程的最大SM值和名称
# print("每个进程的最大SM值:")
# max_sm_value = max(max_sm_values.values(), key=lambda x: x[2])[2]
# print(f"Maximum SM value: {max_sm_value}")
# print(f"Maximum Power: {max_power_usage / 1000.0:.2f} W")
print(f"Maximum GPU Memory: {max_gpu_memory/device.memory_total()*100:.2f} %")