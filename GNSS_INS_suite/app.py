# -*- coding: utf-8 -*-
"""PySide6 桌面界面：批量实验、结果浏览、离线轨迹回放。"""
import sys, csv
from pathlib import Path
import numpy as np

# 打包后由同一个 EXE 的 --cli 模式执行后台实验，避免重复启动 GUI。
if '--cli' in sys.argv:
    from suite import main
    main([a for a in sys.argv[1:] if a!='--cli'])
    sys.exit(0)

from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QUrl
from PySide6.QtGui import QPixmap, QDesktopServices, QTextCursor
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QPushButton,QLabel,QLineEdit,QFileDialog,QComboBox,QPlainTextEdit,QTabWidget,QTableWidget,QTableWidgetItem,QScrollArea,QSlider,QMessageBox,QHeaderView)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from nav_math import load_nav, blh_to_ecef, ecef_delta_to_ned

class Window(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('GNSS/INS 组合导航实验工作台'); self.resize(1200,800)
        self.proc=QProcess(self); self.proc.setProcessChannelMode(QProcess.MergedChannels)
        env=QProcessEnvironment.systemEnvironment(); env.insert("PYTHONUTF8","1"); env.insert("PYTHONUNBUFFERED","1"); self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self.read_log); self.proc.finished.connect(self.finished); self.proc.errorOccurred.connect(self.proc_error)
        self.buffer=''; self.result=None; self.track=None
        central=QWidget(); self.setCentralWidget(central); layout=QVBoxLayout(central)
        head=QLabel('GNSS/INS 组合导航实验工作台'); head.setStyleSheet('font-size:24px;font-weight:600;padding:8px'); layout.addWidget(head)
        form=QFormLayout(); layout.addLayout(form)
        pathrow=QHBoxLayout(); self.root=QLineEdit(r'D:\GNSS_INS' if getattr(sys,'frozen',False) else str(Path(__file__).resolve().parent.parent)); browse=QPushButton('选择项目目录'); browse.clicked.connect(self.choose_root); pathrow.addWidget(self.root); pathrow.addWidget(browse); form.addRow('项目根目录',pathrow)
        self.stage=QComboBox(); self.stage.addItems(['all','joint','robust']); form.addRow('实验范围（全部 / 联合 / 鲁棒）',self.stage)
        row=QHBoxLayout(); self.runbtn=QPushButton('运行实验'); self.runbtn.clicked.connect(self.run); row.addWidget(self.runbtn); openbtn=QPushButton('打开历史结果目录'); openbtn.clicked.connect(self.choose_result); row.addWidget(openbtn); openfolder=QPushButton('资源管理器中打开结果'); openfolder.clicked.connect(self.open_folder); row.addWidget(openfolder); layout.addLayout(row)
        self.status=QLabel('就绪 · 原始工程不会被覆盖'); layout.addWidget(self.status)
        self.tabs=QTabWidget(); layout.addWidget(self.tabs,1)
        self.log=QPlainTextEdit(); self.log.setReadOnly(True); self.tabs.addTab(self.log,'运行日志')
        result=QWidget(); rl=QVBoxLayout(result); self.csvs=QComboBox(); self.csvs.currentIndexChanged.connect(self.load_csv); rl.addWidget(self.csvs); self.table=QTableWidget(); self.table.setEditTriggers(QTableWidget.NoEditTriggers); rl.addWidget(self.table); self.tabs.addTab(result,'精度统计')
        plots=QWidget(); pl=QVBoxLayout(plots); self.images=QComboBox(); self.images.currentIndexChanged.connect(self.load_image); pl.addWidget(self.images); scroll=QScrollArea(); scroll.setWidgetResizable(True); self.image=QLabel('请选择实验结果目录'); self.image.setAlignment(Qt.AlignCenter); scroll.setWidget(self.image); pl.addWidget(scroll); self.tabs.addTab(plots,'实验图表')
        playback=QWidget(); vl=QVBoxLayout(playback); navrow=QHBoxLayout(); self.navs=QComboBox(); self.navs.currentIndexChanged.connect(self.load_selected_nav); navrow.addWidget(self.navs,1); btn=QPushButton('选择 .nav 文件'); btn.clicked.connect(self.choose_nav); navrow.addWidget(btn); vl.addLayout(navrow)
        self.fig=Figure(figsize=(8,5)); self.canvas=FigureCanvasQTAgg(self.fig); self.ax=self.fig.add_subplot(111); vl.addWidget(self.canvas,1)
        playrow=QHBoxLayout(); self.play=QPushButton('播放 / 暂停'); self.play.clicked.connect(self.toggle); playrow.addWidget(self.play); self.slider=QSlider(Qt.Horizontal); self.slider.valueChanged.connect(self.seek); playrow.addWidget(self.slider,1); self.speed=QComboBox(); self.speed.addItems(['1x','10x','50x','100x']); self.speed.setCurrentText('50x'); playrow.addWidget(self.speed); vl.addLayout(playrow); self.info=QLabel('离线回放，非实时传感器输入'); vl.addWidget(self.info); self.tabs.addTab(playback,'轨迹回放')
        self.timer=QTimer(self); self.timer.setInterval(40); self.timer.timeout.connect(self.tick)
    def choose_root(self):
        s=QFileDialog.getExistingDirectory(self,'选择 GNSS_INS 项目根目录',self.root.text());
        if s: self.root.setText(s)
    def run(self):
        if self.proc.state()!=QProcess.NotRunning: return
        root=Path(self.root.text());
        if not (root/'KF-GINS').is_dir(): QMessageBox.warning(self,'路径错误','请选择含 KF-GINS 的 GNSS_INS 目录'); return
        self.log.clear(); self.buffer=''; self.result=None; self.runbtn.setEnabled(False); self.tabs.setCurrentIndex(0); self.status.setText('实验运行中，请勿关闭窗口')
        args=['--root',str(root),'--stage',self.stage.currentText()]
        if getattr(sys,'frozen',False): self.proc.start(sys.executable,['--cli']+args)
        else: self.proc.start(sys.executable,['-u',str(Path(__file__).with_name('suite.py'))]+args)
    def read_log(self):
        s=bytes(self.proc.readAllStandardOutput()).decode('utf-8',errors='replace'); self.log.moveCursor(QTextCursor.MoveOperation.End); self.log.insertPlainText(s); self.buffer+=s
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            if line.startswith('RUN_DIR='): self.result=Path(line[8:].strip())
    def proc_error(self,error):
        self.status.setText('进程启动或运行失败：'+self.proc.errorString()); self.runbtn.setEnabled(self.proc.state()==QProcess.NotRunning)
    def finished(self,code,status):
        self.read_log(); self.runbtn.setEnabled(True); self.status.setText('实验完成' if code==0 and status==QProcess.NormalExit else f'实验失败（{code}），请查看日志')
        if self.result and self.result.is_dir(): self.load_result(self.result)
    def choose_result(self):
        p=QFileDialog.getExistingDirectory(self,'选择任意实验结果目录',str(Path(self.root.text())/'experiments'))
        if p: self.load_result(Path(p))
    def open_folder(self):
        if self.result: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result)))
    def load_result(self,p):
        self.result=p
        for box,files in [(self.csvs,sorted(p.glob('*.csv'))),(self.images,sorted(p.glob('*.png'))),(self.navs,sorted(p.rglob('*.nav')))]:
            box.blockSignals(True); box.clear(); box.addItem('请选择',None)
            for f in files: box.addItem(str(f.relative_to(p)),str(f))
            box.blockSignals(False)
        if self.csvs.count()>1: self.csvs.setCurrentIndex(1)
        if self.images.count()>1: self.images.setCurrentIndex(1)
        self.status.setText(self.status.text()+' | '+str(p))
    def load_csv(self,*_):
        p=self.csvs.currentData();
        if not p: return
        with open(p,encoding='utf-8-sig',newline='') as f: data=list(csv.reader(f))
        if not data: return
        self.table.clear(); self.table.setColumnCount(len(data[0])); self.table.setHorizontalHeaderLabels(data[0]); self.table.setRowCount(min(len(data)-1,10000))
        for i,row in enumerate(data[1:10001]):
            for j,value in enumerate(row[:len(data[0])]):
                try: value=f'{float(value):.7g}'
                except ValueError: pass
                self.table.setItem(i,j,QTableWidgetItem(value))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    def load_image(self,*_):
        p=self.images.currentData();
        if p: self.image.setPixmap(QPixmap(p).scaled(1100,900,Qt.KeepAspectRatio,Qt.SmoothTransformation))
    def choose_nav(self):
        p,_=QFileDialog.getOpenFileName(self,'选择导航解算文件',self.root.text(),'Navigation (*.nav)')
        if p: self.load_navfile(p)
    def load_selected_nav(self,*_):
        if self.navs.currentData(): self.load_navfile(self.navs.currentData())
    def load_navfile(self,p):
        try:
            self.timer.stop(); a=load_nav(Path(p)); step=max(1,len(a)//30000); a=a[np.r_[np.arange(0,len(a)-1,step),len(a)-1]]; xyz=blh_to_ecef(a[:,2:5]); ned=ecef_delta_to_ned(xyz-xyz[0],np.broadcast_to(a[0,2:5],(len(a),3))); self.track=(a,ned); self.ax.clear(); self.ax.plot(ned[:,1],ned[:,0],lw=.7,color='0.7',label='Full track'); self.trace,=self.ax.plot([],[],lw=1.5,label='Played'); self.dot,=self.ax.plot([],[],'ro'); self.ax.set_aspect('equal',adjustable='datalim'); self.ax.set_xlabel('East (m)'); self.ax.set_ylabel('North (m)'); self.ax.grid(alpha=.3); self.ax.legend(); self.slider.setRange(0,len(a)-1); self.slider.setValue(0); self.seek(0)
        except Exception as e: QMessageBox.warning(self,'导航文件错误',str(e))
    def seek(self,i):
        if self.track is None: return
        a,n=self.track; self.trace.set_data(n[:i+1,1],n[:i+1,0]); self.dot.set_data([n[i,1]],[n[i,0]]); self.info.setText(f'GPS周内秒 {a[i,1]:.3f} | 水平速度 {np.linalg.norm(a[i,5:7])*3.6:.2f} km/h | 航向 {a[i,10]:.3f}°'); self.canvas.draw_idle()
    def toggle(self):
        if self.track is None: return
        if self.timer.isActive(): self.timer.stop()
        else:
            if self.slider.value()==self.slider.maximum(): self.slider.setValue(0)
            self.target=self.track[0][self.slider.value(),1]; self.timer.start()
    def tick(self):
        a=self.track[0]; self.target+=.04*int(self.speed.currentText()[:-1]); i=min(len(a)-1,int(np.searchsorted(a[:,1],self.target))); self.slider.setValue(i)
        if i==len(a)-1: self.timer.stop()
    def closeEvent(self,event):
        if self.proc.state()!=QProcess.NotRunning:
            QMessageBox.warning(self,'实验运行中','请等本次进程结束再关闭，避免留下不完整结果。'); event.ignore()
        else: event.accept()

if __name__=='__main__':
    app=QApplication(sys.argv); w=Window(); w.show(); sys.exit(app.exec())
