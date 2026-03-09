@echo off
REM 快速测试脚本 - Windows批处理版本
REM 使用少量数据快速验证整个训练流程

echo ======================================================================
echo 快速测试脚本 - 极速验证训练流程
echo ======================================================================
echo.
echo 配置信息:
echo   训练集样本: 500
echo   验证集样本: 200
echo   测试集样本: 200
echo   Batch size: 32
echo   训练轮数: 2
echo   预计时间: ~20秒
echo ======================================================================
echo.

cd SE-MambaUNet_BP

python train_simple.py ^
    --max_train_samples 500 ^
    --max_val_samples 200 ^
    --max_test_samples 200 ^
    --batch_size 32 ^
    --epochs 2 ^
    --save_dir checkpoints_quick_test

cd ..

echo.
echo ======================================================================
if %ERRORLEVEL% EQU 0 (
    echo 快速测试完成！
) else (
    echo 测试失败，请检查错误信息
)
echo ======================================================================

pause
