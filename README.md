# Polar-ZW 模型权重

默认使用 [polar17.pt](weights/polar17.pt)。[polar43.pt](weights/polar43.pt) 和 [polar83.pt](weights/polar83.pt) 是同一网络使用另外两个随机种子训练的权重。核验已有登记记录时，须选用与登记时相同的权重。

三份文件均为 PyTorch `state_dict`。下载后可对照 [SHA256SUMS](weights/SHA256SUMS) 校验完整性。在仓库根目录打开 PowerShell 后运行

```powershell
Get-FileHash -Algorithm SHA256 .\weights\*.pt
```
