# -*- coding: utf-8 -*-
"""统一组合导航实验入口。所有生成数据写入独立目录。"""
import argparse, csv, os, re, sys, shutil, subprocess, time, json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nav_math import load_nav, blh_to_ecef, ecef_delta_to_ned, interp, rmse, evaluate

HERE = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
DEFAULT_ROOT = (Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent.parent)
NAV = 'KF_GINS_Navresult.nav'
STD = 'KF_GINS_STD.txt'


def csv_write(path, rows):
    if not rows: return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def execute(args, cwd, log, env=None):
    print('运行:', ' '.join(map(str,args)), flush=True)
    with log.open('w', encoding='utf-8') as f:
        p=subprocess.run(list(map(str,args)),cwd=cwd,stdout=f,stderr=subprocess.STDOUT,env=env)
    if p.returncode:
        print(log.read_text(encoding='utf-8',errors='replace')[-3500:])
        raise RuntimeError(f'命令失败 {p.returncode}，日志: {log}')


def build_robust(root, run):
    """仅复制编译必需的源码与依赖，在独立目录补丁和编译。"""
    original=root/'KF-GINS'
    dest=run/'robust_source'
    dest.mkdir()
    for name in ('src','ThirdParty'):
        shutil.copytree(original/name,dest/name)
    for name in ('CMakeLists.txt','LICENSE','LICENSE.txt','README.md','README_CN.md'):
        if (original/name).is_file(): shutil.copy2(original/name,dest/name)
    f=dest/'src'/'kf-gins'/'gi_engine.cpp'
    code=f.read_text(encoding='utf-8-sig')
    anchor=r'\bEKFUpdate\s*\(\s*dz\s*,\s*H_gnsspos\s*,\s*R_gnsspos\s*\)\s*;'
    if len(re.findall(anchor,code)) != 1 or 'void GIEngine::gnssUpdate' not in code:
        raise RuntimeError('源码与已核对接口不一致，停止自动补丁，不修改原工程。')
    inc=(HERE/'robust_update.inc').read_text(encoding='utf-8')
    code='#include <Eigen/Cholesky>\n#include <cstdlib>\n#include <cstdio>\n#include <cmath>\n#include <algorithm>\n'+re.sub(anchor,lambda m:inc,code,count=1)
    f.write_text(code,encoding='utf-8')
    cmake=shutil.which('cmake')
    vs=Path(os.environ.get('ProgramFiles(x86)',r'C:\Program Files (x86)'))/'Microsoft Visual Studio'/'Installer'/'vswhere.exe'
    known=Path(r'D:\visual 2022\vs2022')
    if not cmake:
        paths=[known]
        if vs.is_file():
            out=subprocess.check_output([str(vs),'-latest','-products','*','-requires','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],text=True,errors='replace').strip()
            if out: paths.append(Path(out))
        for p in paths:
            c=p/'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
            if c.is_file(): cmake=str(c); break
    if not cmake: raise RuntimeError('找不到 CMake，请使用 VS2022 Developer PowerShell 或设置 PATH。')
    build=dest/'build'
    execute([cmake,'-S',dest,'-B',build,'-G','Visual Studio 17 2022','-A','x64'],dest,run/'cmake_configure.log')
    execute([cmake,'--build',build,'--config','Release','--parallel','4'],dest,run/'cmake_build.log')
    exe=dest/'bin'/'Release'/'KF-GINS.exe'
    if not exe.is_file(): raise RuntimeError('改进版 EXE 未生成')
    return exe


class Experiment:
    def __init__(self,root,run):
        self.root=root; self.run=run; self.project=root/'KF-GINS'; self.dataset=self.project/'dataset'
        self.exe=self.project/'bin'/'Release'/'KF-GINS.exe'
        self.base=root/'results'/'baseline'
        paths=[self.exe,self.dataset/'Leador-A15.txt',self.dataset/'GNSS-RTK.txt',self.dataset/'truth.nav',self.base/'kf-gins.yaml',self.base/NAV]
        for p in paths:
            if not p.is_file(): raise FileNotFoundError(p)
        self.cfg=yaml.safe_load((self.base/'kf-gins.yaml').read_text(encoding='utf-8-sig'))
        self.lines=[x.split() for x in (self.dataset/'GNSS-RTK.txt').read_text(encoding='utf-8-sig').splitlines() if x.strip()]
        self.g=np.array(self.lines,float)
        if self.g.ndim!=2 or self.g.shape[1]!=7 or not np.isfinite(self.g).all() or np.any(self.g[:,4:]<=0) or np.any(np.diff(self.g[:,0])<=0): raise ValueError('GNSS 文件必须为有效的7列格式')
        base=load_nav(self.base/NAV); self.t=base[:,1].copy(); self.origin=self.t[0]
        truth=load_nav(self.dataset/'truth.nav',truth=True); target=truth[:,1]
        j=np.clip(np.searchsorted(self.t,target),1,len(self.t)-1)
        self.ref=truth[(target>=self.t[0])&(target<=self.t[-1])&((self.t[j]-self.t[j-1])<=.02)]
        if len(self.ref)<2: raise ValueError('无共同参考时间')
        self.xyz=blh_to_ecef(self.ref[:,2:5]); self.elapsed=self.ref[:,1]-self.origin
        self.base_ned,_,_=evaluate(base,self.ref,self.xyz); self.old=float(rmse(np.linalg.norm(self.base_ned[:,:2],axis=1)))
        self.mid=(self.t[0]+self.t[-1])/2
        self.rows=[]; self.curves={}
        print(f'共同评价样本 {len(self.ref):,}，原始基准水平 RMSE {self.old:.9f} m')

    def make_gnss(self,path,r,scenario):
        """确定性注入偏移；保持原标准差，模拟未报告的异常。"""
        rows=[x.copy() for x in self.lines]; t=self.g[:,0]; elapsed=t-self.origin
        offset=np.zeros((len(t),3)); rng=np.random.default_rng(20261215)
        if scenario=='spike':
            for sec in (200, 500, 900):
                k=np.argmin(abs(elapsed-sec))
                if abs(elapsed[k]-sec)<2: offset[k]=[3,-2,1]
        elif scenario=='intermittent':
            ix=np.flatnonzero((elapsed>=600)&(elapsed<660))[::3]
            offset[ix]=rng.choice([-1.,1.],size=(len(ix),3))*[.5,.5,.2]
        elif scenario=='bias':
            offset[(elapsed>=1000)&(elapsed<1020)]=[.20,-.15,.10]
        elif scenario!='clean': raise ValueError(scenario)
        flags=np.any(offset!=0,axis=1)
        if scenario!='clean' and not flags.any(): raise ValueError('异常区间内无可用数据')
        if r==1 and scenario=='clean': shutil.copyfile(self.dataset/'GNSS-RTK.txt',path)
        else:
            # 局部 NED 米级偏移 -> WGS84 经纬高；小偏移使用局部曲率半径近似。
            for i,row in enumerate(rows):
                if flags[i]:
                    lat,lon,h=self.g[i,1:4]; b=np.deg2rad(lat); e2=6.6943799901413165e-3; a=6378137.
                    n=a/np.sqrt(1-e2*np.sin(b)**2); m=a*(1-e2)/(1-e2*np.sin(b)**2)**1.5
                    dn,de,dd=offset[i]; row[1:4]=[f'{lat+np.rad2deg(dn/(m+h)):.12f}',f'{lon+np.rad2deg(de/((n+h)*np.cos(b))):.12f}',f'{h-dd:.9f}']
                if r!=1: row[4:7]=[format(float(x)*r,'.17g') for x in row[4:7]]
            path.write_text('\n'.join(' '.join(row) for row in rows)+'\n',encoding='utf-8')
        return flags

    def case(self,name,r=1.,vrw=1.,scenario='clean',mode=-1,exe=None):
        case=self.run/name; out=case/'output'; out.mkdir(parents=True)
        cfg=deepcopy(self.cfg); cfg['imunoise']['vrw']=[float(x)*vrw for x in cfg['imunoise']['vrw']]
        gnss=case/'GNSS-RTK.txt'; flags=self.make_gnss(gnss,r,scenario)
        csv_write(case/'injected_observations.csv',[dict(GPS_Time_s=float(t),Injected=int(f)) for t,f in zip(self.g[:,0],flags) if f])
        cfg.update(imupath=(self.dataset/'Leador-A15.txt').as_posix(),gnsspath=gnss.as_posix(),outputpath=out.as_posix())
        config=case/'config.yaml'; config.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        env=os.environ.copy(); env['GINS_ROBUST_MODE']=str(max(0,mode))
        clock=time.perf_counter(); execute([exe or self.exe,config],self.project,case/'run.log',env); runtime=time.perf_counter()-clock
        nav=load_nav(out/NAV)
        if len(nav)!=len(self.t) or not np.allclose(nav[:,1],self.t,rtol=0,atol=1e-6): raise ValueError(f'{name}: 导航时间轴变化，停止公平比较')
        ned,vel,att=evaluate(nav,self.ref,self.xyz); h=np.linalg.norm(ned[:,:2],axis=1); d=np.linalg.norm(ned,axis=1)
        train=self.ref[:,1]<self.mid; test=~train
        if scenario=='spike': window=np.logical_or.reduce([abs(self.elapsed-s)<=5 for s in (200,500,900)])
        elif scenario=='intermittent': window=(self.elapsed>=600)&(self.elapsed<680)
        elif scenario=='bias': window=(self.elapsed>=1000)&(self.elapsed<1040)
        else: window=np.ones(len(h),bool)
        row=dict(Case=name,Scenario=scenario,Mode=mode,R_STD_scale=r,VRW_scale=vrw,Samples=len(h),Horizontal_RMSE_m=float(rmse(h)),Position_3D_RMSE_m=float(rmse(d)),Horizontal_P95_m=float(np.percentile(h,95)),Horizontal_Max_m=float(h.max()),Velocity_3D_RMSE_mps=float(rmse(np.linalg.norm(vel,axis=1))),Yaw_RMSE_deg=float(rmse(att[:,2])),First_half_3D_RMSE_m=float(rmse(d[train])),Second_half_3D_RMSE_m=float(rmse(d[test])),Event_Horizontal_RMSE_m=float(rmse(h[window])) if window.any() else '',Event_Max_m=float(h[window].max()) if window.any() else '',Runtime_s=runtime,NIS_Records=0,Rejected=0,Downweighted=0,TP='',FP='',FN='',TN='',Precision='',Recall='',False_positive_rate='')
        logs=[]
        for line in (case/'run.log').read_text(encoding='utf-8',errors='replace').splitlines():
            if line.startswith('GINS_NIS,'):
                _,ts,nis,factor,action=line.split(','); ts=float(ts); nis=float(nis); action=int(action)
                i=int(np.argmin(abs(self.g[:,0]-ts)))
                if abs(self.g[i,0]-ts)>1e-5: raise ValueError('NIS 日志时间无法匹配 GNSS 输入')
                logs.append(dict(GPS_Time_s=ts,NIS=nis,R_factor=float(factor),Action=action,Injected=int(flags[i])))
        if mode>=0:
            if not logs: raise RuntimeError('无 NIS 日志，改进版程序未生效')
            if len({x['GPS_Time_s'] for x in logs}) != len(logs): raise ValueError('NIS 日志时间重复')
            csv_write(case/'nis_log.csv',logs)
            actual=np.array([x['Injected'] for x in logs],bool); detected=np.array([x['NIS']>16.266236 if mode==0 else x['Action']!=0 for x in logs],bool)
            tp=int(np.sum(actual&detected)); fp=int(np.sum(~actual&detected)); fn=int(np.sum(actual&~detected)); tn=int(np.sum(~actual&~detected))
            row.update(NIS_Records=len(logs),Rejected=sum(x['Action']==2 for x in logs),Downweighted=sum(x['Action']==1 for x in logs),TP=tp,FP=fp,FN=fn,TN=tn,Precision=tp/(tp+fp) if tp+fp else '',Recall=tp/(tp+fn) if tp+fn else '',False_positive_rate=fp/(fp+tn) if fp+tn else '')
        self.rows.append(row); csv_write(self.run/'all_metrics.csv',self.rows)
        step=max(1,len(h)//30000); self.curves[name]=(self.elapsed[::step].copy(),h[::step].copy())
        print(f'{name}: H RMSE={row["Horizontal_RMSE_m"]:.6f} m, 3D={row["Position_3D_RMSE_m"]:.6f} m',flush=True)
        return row

    def joint(self):
        rows=[]
        for r,v in [(1,1)]+[(r,v) for r in (.5,1,2) for v in (.5,1,2) if (r,v)!=(1,1)]:
            row=self.case(f'joint_R{r:g}_V{v:g}',r,v); rows.append(row)
            if r==v==1 and abs(row['Horizontal_RMSE_m']-self.old)>1e-5: raise RuntimeError('基准精度不一致')
        csv_write(self.run/'joint_metrics.csv',rows)
        best=min(rows,key=lambda x:x['First_half_3D_RMSE_m'])
        (self.run/'joint_selection.json').write_text(json.dumps(best,indent=2),encoding='utf-8')
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,key,title in zip(axes,['First_half_3D_RMSE_m','Second_half_3D_RMSE_m'],['First half (selection)','Second half (check)']):
            arr=np.array([[next(x[key] for x in rows if x['R_STD_scale']==r and x['VRW_scale']==v)*100 for v in (.5,1,2)] for r in (.5,1,2)])
            im=ax.imshow(arr); ax.set_xticks(range(3),['0.5','1','2']); ax.set_yticks(range(3),['0.5','1','2']); ax.set_xlabel('VRW multiplier'); ax.set_ylabel('GNSS STD multiplier'); ax.set_title(title)
            for i in range(3):
                for j in range(3): ax.text(j,i,f'{arr[i,j]:.3f}',ha='center',va='center',color='white' if arr[i,j]<arr.mean() else 'black')
            fig.colorbar(im,ax=ax,label='3D RMSE (cm)')
        self.save(fig,'joint_heatmap.png')

    def robust(self):
        exe=build_robust(self.root,self.run)
        rows=[]
        for scenario in ('clean','spike','intermittent','bias'):
            for mode,label in [(0,'EKF'),(1,'Gate'),(2,'Adaptive')]:
                row=self.case(f'{scenario}_{label}',scenario=scenario,mode=mode,exe=exe); rows.append(row)
                if scenario=='clean' and mode==0 and abs(row['Horizontal_RMSE_m']-self.old)>1e-5: raise RuntimeError('监测模式与原始基准不一致')
            subset=rows[-3:]; fig,ax=plt.subplots(figsize=(11,4))
            for x in subset:
                t,h=self.curves[x['Case']]; ax.plot(t,h,label=x['Case'],lw=.9)
            ax.set_xlabel('Time (s)'); ax.set_ylabel('Horizontal error (m)'); ax.set_title(scenario); ax.grid(alpha=.3); ax.legend(); self.save(fig,f'{scenario}_comparison.png')
            fig,ax=plt.subplots(figsize=(11,4))
            for x in subset:
                with (self.run/x['Case']/'nis_log.csv').open(encoding='utf-8-sig') as f: rec=list(csv.DictReader(f))
                ts=np.array([float(z['GPS_Time_s'])-self.origin for z in rec]); nis=np.array([float(z['NIS']) for z in rec]); mask=nis>=0
                ax.plot(ts[mask],np.maximum(nis[mask],1e-8),'.',ms=2,label=x['Case'])
            ax.axhline(7.814728,ls='--',label='95% chi-square (3 dof)'); ax.axhline(16.266236,ls=':',label='99.9% chi-square (3 dof)'); ax.set_yscale('log'); ax.set_xlabel('Time (s)'); ax.set_ylabel('Pre-update NIS'); ax.grid(alpha=.3); ax.legend(); self.save(fig,f'{scenario}_nis.png')
        csv_write(self.run/'robust_metrics.csv',rows)
        fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(4)
        for i,label in enumerate(('EKF','Gate','Adaptive')):
            values=[next(r['Event_Horizontal_RMSE_m'] for r in rows if r['Case']==f'{s}_{label}') for s in ('clean','spike','intermittent','bias')]
            ax.bar(x+(i-1)*.24,values,.24,label=label)
        ax.set_xticks(x,['clean (full)','spike','intermittent','bias']); ax.set_ylabel('Event horizontal RMSE (m)'); ax.legend(); self.save(fig,'robust_comparison.png')

    def save(self,fig,name):
        fig.tight_layout(); fig.savefig(self.run/name,dpi=170); plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=DEFAULT_ROOT); p.add_argument('--stage',choices=['all','joint','robust'],default='all'); 
    a=p.parse_args(argv); root=a.root.resolve()
    if not str(root).isascii(): raise ValueError('请使用纯英文项目路径')
    base=root/'results'/'baseline'; size=sum(x.stat().st_size for x in base.glob('*') if x.is_file())
    need=max(4*1024**3,int(size*(21 if a.stage=='all' else 12)*1.15+2*1024**3))
    if shutil.disk_usage(root).free<need: raise RuntimeError(f'磁盘空间不足，建议可用 {need/1024**3:.1f} GiB')
    run=root/'experiments'/'advanced_suite'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); run.mkdir(parents=True)
    print('RUN_DIR='+str(run),flush=True)
    e=Experiment(root,run)
    if a.stage in ('all','joint'): e.joint()
    if a.stage in ('all','robust'): e.robust()
    (run/'COMPLETED.txt').write_text(a.stage,encoding='utf-8'); print('全部指定任务完成:',run)

if __name__=='__main__': main()
