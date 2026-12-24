"""Local assistant dialog, available while the destination controls are idle."""
import json
import os
import sys
from time import monotonic

from PySide6.QtCore import QProcess,QProcessEnvironment,QTimer,Qt
from PySide6.QtWidgets import (QDialog,QHBoxLayout,QVBoxLayout,QLabel,
                               QLineEdit,QPushButton,QPlainTextEdit)
from . import assistant as ai


class Advice(QDialog):
    def __init__(self,parent,destination):
        super().__init__(parent,Qt.Dialog|Qt.FramelessWindowHint)
        self.setWindowTitle("JETANK AI 도우미")
        self.setFixedSize(748,428)
        self.setStyleSheet("""
          QDialog { background:#f7f9fd; border:1px solid #cad6eb; }
          QLabel#tag { color:#236558; background:#dff3ed; border-radius:8px; padding:6px 11px;
                       font-size:13px; font-weight:bold; }
          QLabel#record { color:#214789; font-size:14px; font-weight:bold; padding:9px;
                          background:#e6eefe; border-radius:8px; }
          QPlainTextEdit, QLineEdit { background:white; border:1px solid #cad6eb; padding:8px;
                                      border-radius:8px; font-size:16px; }
          QLineEdit { min-height:26px; }
          QLineEdit:focus { border:2px solid #3156a4; }
        """)
        self.source = destination
        self.record = destination.result
        self.selection = self.job = self.proc = self.metrics = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18,13,18,14)
        layout.setSpacing(9)

        def button(text,slot,primary=False):
            item = QPushButton(text)
            item.setAutoDefault(False)
            if primary:
                item.setObjectName("primary")
            item.clicked.connect(slot)
            item.setMinimumWidth(86)
            return item

        def line(*items):
            box = QHBoxLayout()
            for item in items:
                if item is None:
                    box.addStretch()
                else:
                    box.addWidget(item)
            layout.addLayout(box)

        title = QLabel("AI 도우미")
        title.setObjectName("mode")
        tag = QLabel("Qwen3 0.6B  ·  기기 내 실행")
        tag.setObjectName("tag")
        self.exit = button("닫기",self.reject)
        line(title,tag,None,self.exit)
        self.record_line = QLabel("최근 작업    "+ai.facts(self.record))
        self.record_line.setObjectName("record")
        self.record_line.setWordWrap(True)
        layout.addWidget(self.record_line)
        self.summary = button("작업 요약",lambda:self.start("summary"))
        self.error = button("오류 설명",lambda:self.start("error"))
        self.status = QLabel("입력 대기")
        self.status.setObjectName("caption")
        self.cancel = button("응답 중단",self.abort)
        line(self.summary,self.error,None,self.status,self.cancel)
        self.answer = QPlainTextEdit()
        self.answer.setReadOnly(True)
        self.answer.setPlainText("최근 작업에 대해 묻거나 목적지를 제안받을 수 있습니다.\n"
                                 "목적지를 선택해도 주행하려면 경로 승인과 출발이 필요합니다.")
        layout.addWidget(self.answer,1)
        self.prompt = QLineEdit()
        self.prompt.setMaxLength(120)
        self.prompt.setPlaceholderText("질문 또는 ‘파란색 작업 구역으로 가고 싶어’")
        self.prompt.textChanged.connect(self.clear_selection)
        self.prompt.returnPressed.connect(lambda:self.start("ask"))
        self.ask = button("질문하기",lambda:self.start("ask"))
        self.propose = button("목적지 제안",lambda:self.start("goal"),True)
        line(self.prompt,self.ask,self.propose)
        self.hint = QLabel("AI 답변은 참고용입니다. 차량에 명령을 보내지 않습니다.")
        self.hint.setObjectName("caption")
        self.apply = button("목적지로 선택",self.confirm,True)
        line(self.hint,None,self.apply)
        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        self.idle()

    def idle(self):
        for w in (self.summary,self.error,self.prompt,self.ask,self.propose):
            w.setEnabled(not self.proc)
        self.cancel.setEnabled(bool(self.proc))
        self.apply.setEnabled(bool(self.selection and not self.proc))

    def clear_selection(self):
        self.selection = None
        self.apply.setEnabled(False)

    def start(self,kind):
        if self.proc or not self.source.can_consult():
            return
        self.clear_selection()
        self.metrics = None
        options = self.source.suggestions()
        try:
            data = ai.request(kind,self.prompt.text(),self.record,options)
        except ValueError as error:
            self.status.setText("기록 및 경로 확인")
            self.answer.setPlainText(str(error))
            return
        self.job = data,self.source.context(),options
        self.status.setText("모델 준비 중")
        self.answer.setPlainText(self.fallback()+"\n\n기기에서 답변을 준비하고 있습니다.")
        self.started = monotonic()
        proc = self.proc = QProcess(self)
        env = QProcessEnvironment()
        for key in ("PATH","HOME","LANG","LD_LIBRARY_PATH","LLAMA_MODEL_PATH","VIRTUAL_ENV"):
            if key in os.environ:
                env.insert(key,os.environ[key])
        env.insert("OPENBLAS_NUM_THREADS","1")
        env.insert("OMP_NUM_THREADS","2")
        proc.setProcessEnvironment(env)
        proc.setStandardErrorFile(QProcess.nullDevice())
        proc.finished.connect(lambda *_:self.receive(proc))
        proc.errorOccurred.connect(lambda error:self.failed(proc,error))
        self.idle()
        proc.start(sys.executable,["-B","-u","-m","agv_system.panel.assistant"])
        if self.proc is proc:
            proc.write((json.dumps(data,ensure_ascii=False)+"\n").encode("utf8"))
            proc.closeWriteChannel()

    def fallback(self):
        kind = self.job[0]["kind"]
        if kind=="error":
            return ai.explain(self.record)
        if kind=="summary":
            return ai.facts(self.record)
        return "목적지는 별도로 확인한 뒤 선택할 수 있습니다." if kind=="goal" else ""

    def failed(self,proc,error):
        if self.proc is proc and error==QProcess.FailedToStart:
            self.receive(proc)

    def receive(self,proc):
        if self.proc is not proc:
            return
        self.proc = None
        proc.deleteLater()
        data,context,options = self.job
        try:
            result = json.loads(bytes(proc.readAllStandardOutput()))
            text = result["answer"]
            if not isinstance(text,str) or not text.strip() or len(text)>640:
                raise ValueError()
            self.metrics = result
            self.status.setText("Qwen  ·  %.1f초" % (monotonic()-self.started))
            if data["kind"]=="goal":
                key = ai.requested(data["text"],options)
                if text!=ai.LABELS[key] or context!=self.source.context() or self.source.suggestions().get(key)!=options[key]:
                    self.status.setText("제안 보류")
                    text = "답변과 요청이 다르거나 경로가 변경됐습니다. 다시 확인하세요."
                else:
                    route = options[key]
                    self.selection = context,key,route
                    text = "목적지 제안    "+ai.LABELS[key]+"\n"
                    text += " → ".join(ai.LABELS[k] for k in route["path"])
                    text += "\n"+("180° 회전 후 " if route.get("pivot") else "")
                    text += ("시계 방향" if route.get("direction")=="cw" else "반시계 방향")
                    if route.get("seconds"):
                        text += "   ·   약 %.1f초" % route["seconds"]
                    text += "   ·   승인 전" if self.source.data else "   ·   연결 전 미리보기"
            elif data["kind"] in ("error","summary") and text not in data["choices"]:
                raise ValueError()
            self.answer.setPlainText(text)
        except (KeyError,TypeError,ValueError):
            self.clear_selection()
            self.status.setText("AI 응답 없음")
            self.answer.setPlainText((self.fallback()+"\n기기에서 답변을 받지 못했습니다. 모델과 실행 환경을 확인하세요.").strip())
        self.idle()

    def poll(self):
        if not self.source.can_consult():
            self.reject()
        elif self.proc:
            elapsed = monotonic()-self.started
            self.status.setText("답변 준비 중  ·  %d초" % elapsed)
            if elapsed>75:
                self.abort("응답 시간 초과")
        elif self.selection and self.selection[0]!=self.source.context():
            self.clear_selection()
            self.status.setText("경로 변경 · 다시 요청하세요")

    def confirm(self):
        if self.selection and not self.proc:
            self.accept()

    def abort(self,message=None):
        if self.proc:
            proc,self.proc = self.proc,None
            proc.kill()
            proc.waitForFinished(500)
            proc.deleteLater()
            self.status.setText(message or "응답 중단")
            self.answer.setPlainText(self.fallback())
            self.idle()

    def done(self,code):
        self.timer.stop()
        self.abort()
        super().done(code)
