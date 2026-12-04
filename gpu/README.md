# Windows research runner

Install 64-bit Python 3.12, a working NVIDIA display driver and VS Code. Open the research workspace in the local Codex IDE extension. Run 07_SETUP_GPU.cmd then 10_CONTINUE_RESEARCH.cmd. Both accept --no-pause for use from a terminal. The Python worker is independent of a chat session. While it runs, use a second terminal to read runs/research/CHAT_STATUS.md and the current attempt's console.log. A reboot interrupts the current job. Completed jobs are detected on restart.

The optional 11_ENABLE_LOGIN_RESUME.cmd creates a per-user Windows Task Scheduler logon task named MOLAR-OA Research Resume under the current account. To unregister it from PowerShell, run:

```powershell
Unregister-ScheduledTask -TaskName 'MOLAR-OA Research Resume' -Confirm:$false
```

A separate 08_RUN_GPU.cmd reproduces the fixed historical CatBoost and TabM comparisons, followed by a default-seed residual study. Review gpu/research_plan.json before starting a different question. XGBoost and CatBoost deliberately use the CPU. Neural models use CUDA and require a working CUDA backward pass. Features are grouped by source and all decisions are made from development predictions. Each residual model trains on base-model log odds from other training PSUs.
