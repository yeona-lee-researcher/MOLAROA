"""Ask local ChatGPT-authenticated Codex to select an untested, executable data hypothesis."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gpu.research import DEFAULT,single_worker,write


def codex_binary():
    installed=shutil.which("codex")
    if installed:
        return installed
    extensions=Path.home()/".vscode/extensions"
    for extension in sorted(extensions.glob("openai.chatgpt-*"),reverse=True):
        for relative in ["bin/windows-x86_64/codex.exe","bin/windows-aarch64/codex.exe"]:
            if (extension/relative).is_file():
                return str(extension/relative)
    return None


def run(folder,device):
    import pandas as pd
    from gpu.hypothesis_models import ARMS
    from gpu.explore_more import run as run_followups
    guide=folder/"CODEX_NEXT.md"
    def note(message):
        write(guide,message+"\n")
        p=folder/"CHAT_STATUS.md"
        contents=p.read_text(encoding="utf-8") if p.exists() else ""
        write(p,contents.split("\n## Local Codex")[0]+"\n## Local Codex\n"+message+"\n")
        print(message,flush=True)
    state=folder/"agent_hypotheses.json"
    recipes=json.loads((ROOT/"gpu/hypotheses.json").read_text(encoding="utf-8"))
    previous=json.loads(state.read_text(encoding="utf-8")) if state.exists() else []
    pairs={(s["recipe"],s["arm"]) for s in recipes}
    recipes+= [s for s in previous if (s["recipe"],s["arm"]) not in pairs]
    cli=codex_binary()
    env={k:v for k,v in os.environ.items() if k not in ["OPENAI_API_KEY","CODEX_API_KEY","OPENAI_BASE_URL"]}
    def request(arguments,**kw):
        return subprocess.run([cli,*arguments],env=env,encoding="utf-8",errors="replace",**kw)
    if not cli:
        note("The local Python queue completed. Open the VS Code Codex tab to register the next evidence-backed data hypothesis. For automatic suggestions, install the official Codex CLI and sign in with ChatGPT.")
        return
    login=request(["login","status"],capture_output=True,timeout=30)
    if login.returncode or "chatgpt" not in (login.stdout+login.stderr).lower():
        note("Local Python results are ready. Run codex login and choose ChatGPT to enable automatic proposals, then resume.")
        return
    while True:
        if "Candidate ready" in (folder/"CHAT_STATUS.md").read_text(encoding="utf-8"):
            note("A development candidate met the research gate. Freeze model, input contract and operating point before independent validation.")
            return
        combined=folder/"registered_and_agent.json"
        write(combined,json.dumps(recipes,ensure_ascii=False,indent=2))
        # A crash after accepting a proposal resumes its seed jobs before asking for another.
        run_followups(folder,device,combined)
        if "Candidate ready" in (folder/"CHAT_STATUS.md").read_text(encoding="utf-8"):
            continue
        tested={(s["recipe"],s["arm"]) for s in recipes}
        remaining=sorted((r,a) for r in ARMS for a in ARMS[r] if (r,a) not in tested)
        if not remaining:
            note("All implemented data hypotheses have been evaluated. Review discovery.csv with workspace Codex. Add source-backed fields or a new model recipe, then resume. Independent labels are needed for confirmation.")
            return
        choices=[" / ".join(pair) for pair in remaining]+["need_new_data"]
        result=pd.read_csv(folder/"data_hypotheses.csv").groupby(["recipe","model"])[["auroc","average_precision","brier"]].median().round(4)
        prompt=("Choose one untested named data/architecture pair for older-adult oral screening. Use the aggregate development metrics and a defensible data hypothesis. If further tests are uninformative choose need_new_data. Provide the reason. No tool calls or individual data are needed.\n"+result.to_string()+"\nAllowed choices: "+json.dumps(choices))
        schema={"type":"object","properties":{"choice":{"type":"string","enum":choices},"reason":{"type":"string"}},"required":["choice","reason"],"additionalProperties":False}
        with tempfile.TemporaryDirectory() as temporary:
            temp=Path(temporary)
            (temp/"schema.json").write_text(json.dumps(schema),encoding="utf-8")
            response=request(["exec","--skip-git-repo-check","--sandbox","read-only","--output-schema","schema.json",
                              "-o","choice.json","-"],cwd=temp,input=prompt,capture_output=True,timeout=300)
            if response.returncode or not (temp/"choice.json").exists():
                note("Local Codex did not return a proposal. Check codex login status and available ChatGPT usage. The Python results are saved. Resume after resolving the local CLI issue.")
                return
            item=json.loads((temp/"choice.json").read_text(encoding="utf-8"))
        if item["choice"] not in choices or not item["reason"].strip():
            raise ValueError("Codex returned an unsupported hypothesis.")
        if item["choice"]=="need_new_data":
            note("Codex recommends a new measurement or cohort. "+item["reason"])
            return
        recipe,arm=item["choice"].split(" / ")
        record=dict(name=recipe+"_"+arm,recipe=recipe,arm=arm,question=item["reason"])
        previous.append(record)
        recipes.append(record)
        write(state,json.dumps(previous,ensure_ascii=False,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--root",type=Path,default=DEFAULT)
    args=p.parse_args()
    folder=args.root.resolve()
    with single_worker(folder/"worker.lock"):
        if "Candidate ready" not in (folder/"CHAT_STATUS.md").read_text(encoding="utf-8"):
            run(folder,args.device)
