import sys,tempfile,pathlib,os,shutil
import numpy as np,yaml
import suite
with tempfile.TemporaryDirectory() as tmp:
    root=pathlib.Path(tmp); ds=root/'KF-GINS/dataset'; ds.mkdir(parents=True); base=root/'results/baseline'; base.mkdir(parents=True); exe=root/'KF-GINS/bin/Release/KF-GINS.exe'; exe.parent.mkdir(parents=True)
    # 稀疏合成时段，每段0.01s采样。只为检查流程，不是导航算法测试。
    origin=456300.; t=np.concatenate([origin+x+np.arange(10)*.01 for x in [0,200,500,600,601,602,603,650,900,1000,1001,1010,1020,1100,2000]])
    nav=np.zeros((len(t),11)); nav[:,1]=t; nav[:,2]=30.; nav[:,3]=114.; nav[:,4]=20.
    truth=nav.copy(); truth[:,4]+=.01
    np.savetxt(base/suite.NAV,nav,fmt='%.12f'); np.savetxt(ds/'truth.nav',truth,fmt='%.12f')
    gnss=np.column_stack([t[::10],nav[::10,2:5],np.full((len(t[::10]),3),.01)]); np.savetxt(ds/'GNSS-RTK.txt',gnss,fmt='%.12f'); (ds/'Leador-A15.txt').write_text('mock')
    (base/'kf-gins.yaml').write_text(yaml.safe_dump({'imunoise':{'vrw':[.03]*3}})); exe.write_text('mock')
    # 模拟外部 C++ 执行器；写入固定导航结果与模拟NIS日志。
    def mock(args,cwd,log,env=None):
        cfg=yaml.safe_load(pathlib.Path(args[-1]).read_text()); out=pathlib.Path(cfg['outputpath']); shutil.copyfile(base/suite.NAV,out/suite.NAV)
        gn=np.loadtxt(cfg['gnsspath']); log.write_text('\n'.join(f'GINS_NIS,{a[0]:.9f},1,1,0' for a in gn))
    suite.execute=mock; suite.build_robust=lambda *a:exe
    run=root/'run';run.mkdir(); e=suite.Experiment(root,run); e.joint(); e.robust()
    assert len(e.rows)==21 and len(list(run.glob('*.png')))==10
    assert (run/'robust_metrics.csv').exists() and (run/'spike_Adaptive/nis_log.csv').exists()
    assert np.count_nonzero(e.make_gnss(run/'inj.txt',1,'spike'))==3
    assert abs(e.old)<1e-8
    print('MOCK WORKFLOW PASS',len(e.rows),len(list(run.glob('*.png'))))
