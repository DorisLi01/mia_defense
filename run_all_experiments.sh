#!/bin/bash

# 扩散模型MIA实验运行脚本

echo "================================"
echo "扩散模型MIA实验运行脚本"
echo "================================"

# 创建results目录
mkdir -p results

# 1. PIA攻击实验
echo -e "\n[1/12] PIA攻击 - 无防御"
python main_diffusion.py --attack=True --attack-type=pia --defense=False --data=CIFAR10 --model=DDPM

echo -e "\n[2/12] PIA攻击 - DNPD防御"
python main_diffusion.py --attack=True --attack-type=pia --defense=True --defense-type=DNPD --data=CIFAR10 --model=DDPM

echo -e "\n[3/12] PIA攻击 - TCD防御"
python main_diffusion.py --attack=True --attack-type=pia --defense=True --defense-type=TCD --data=CIFAR10 --model=DDPM

echo -e "\n[4/12] PIA攻击 - NME防御"
python main_diffusion.py --attack=True --attack-type=pia --defense=True --defense-type=NME --data=CIFAR10 --model=DDPM

echo -e "\n[5/12] PIA攻击 - FDNI防御"
python main_diffusion.py --attack=True --attack-type=pia --defense=True --defense-type=FDNI --data=CIFAR10 --model=DDPM

echo -e "\n[6/12] PIA攻击 - EDF防御"
python main_diffusion.py --attack=True --attack-type=pia --defense=True --defense-type=EDF --data=CIFAR10 --model=DDPM

# 2. SecMI攻击实验
echo -e "\n[7/12] SecMI攻击 - 无防御"
python main_diffusion.py --attack=True --attack-type=secmi --defense=False --data=CIFAR10 --model=DDPM

echo -e "\n[8/12] SecMI攻击 - DNPD防御"
python main_diffusion.py --attack=True --attack-type=secmi --defense=True --defense-type=DNPD --data=CIFAR10 --model=DDPM

echo -e "\n[9/12] SecMI攻击 - TCD防御"
python main_diffusion.py --attack=True --attack-type=secmi --defense=True --defense-type=TCD --data=CIFAR10 --model=DDPM

echo -e "\n[10/12] SecMI攻击 - NME防御"
python main_diffusion.py --attack=True --attack-type=secmi --defense=True --defense-type=NME --data=CIFAR10 --model=DDPM

echo -e "\n[11/12] SecMI攻击 - FDNI防御"
python main_diffusion.py --attack=True --attack-type=secmi --defense=True --defense-type=FDNI --data=CIFAR10 --model=DDPM

echo -e "\n[12/12] SecMI攻击 - EDF防御"
python main_diffusion.py --attack=True --attack-type=secmi --defense=True --defense-type=EDF --data=CIFAR10 --model=DDPM

echo -e "\n================================"
echo "所有实验完成!"
echo "结果保存在 results/ 目录下"
echo "================================"
