import json, os, re, shutil, subprocess
from google import genai

MODEL = "gemini-3.5-flash-lite"   # change if you get a model error
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# ---------- safe command runner: fixed commands only, shell=False ----------
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=10, shell=False)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "command failed")
    return r.stdout

# ---------- tools: each returns structured data ----------
def cpu_info():
    out = run(["lscpu"])
    want = ["Architecture", "Model name", "CPU(s)", "Thread(s) per core", "Core(s) per socket", "CPU max MHz"]
    d = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip() in want:
                d[k.strip()] = v.strip()
    return d

def memory_usage():
    d = {}
    for line in open("/proc/meminfo"):
        if line.startswith(("MemTotal", "MemAvailable", "SwapTotal")):
            k, v = line.split(":")
            d[k] = round(int(v.split()[0]) / 1024 / 1024, 2)
    d["unit"] = "GiB"
    return d

def disk_info():
    return json.loads(run(["lsblk", "-J", "-o", "NAME,SIZE,TYPE,TRAN,MODEL,ROTA"]))

def gpu_info():
    lines = [l for l in run(["lspci"]).splitlines() if re.search(r"VGA|3D|Display", l)]
    return {"gpus": lines or "No GPU found in lspci output"}

def os_info():
    d = {"kernel": run(["uname", "-r"]).strip()}
    try:
        for line in open("/etc/os-release"):
            if line.startswith("PRETTY_NAME"):
                d["os"] = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return d

def ram_slots():
    # needs root: uses a scoped sudo rule for this ONE command; agent itself never runs as root
    path = shutil.which("dmidecode") or "/usr/sbin/dmidecode"
    try:
        out = run(["sudo", "-n", path, "-t", "memory"])
    except Exception as e:
        return {"error": f"dmidecode not usable ({e}).",
                "partial_data": "Only total installed RAM is known; slot count and max capacity are unavailable."}
    cap = re.search(r"Maximum Capacity:\s*(.+)", out)
    num = re.search(r"Number Of Devices:\s*(\d+)", out)
    sizes = re.findall(r"^\s+Size:\s*(.+)", out, re.M)
    used = [s for s in sizes if "No Module" not in s]
    return {"maximum_capacity": cap.group(1) if cap else "unknown",
            "total_slots": int(num.group(1)) if num else len(sizes),
            "used_slots": len(used), "installed_modules": used}

# ---------- ALLOW-LIST: name -> (function, required binary, description) ----------
ALL_TOOLS = {
    "cpu_info": (cpu_info, "lscpu", "CPU model, cores, threads, architecture, max speed"),
    "memory_usage": (memory_usage, None, "Total/available RAM and swap"),
    "disk_info": (disk_info, "lsblk", "Disks, sizes, type, interface (NVMe/SATA), SSD vs HDD (ROTA 0 = SSD)"),
    "gpu_info": (gpu_info, "lspci", "Graphics cards / GPU"),
    "os_info": (os_info, "uname", "Operating system and kernel version"),
    "ram_slots": (ram_slots, "dmidecode", "RAM slots total/used and max supported capacity (needs root)"),
}
# Portability: register only the tools whose binaries exist on this machine
AVAILABLE = {n: t for n, t in ALL_TOOLS.items() if t[1] is None or shutil.which(t[1])}
MISSING = [n for n in ALL_TOOLS if n not in AVAILABLE]
CACHE = {}  # tool results reused for follow-up questions

def llm(prompt):
    return client.models.generate_content(model=MODEL, contents=prompt).text

def pick_tools(question, history):
    menu = "\n".join(f"- {n}: {t[2]}" for n, t in AVAILABLE.items())
    text = llm(f"""You route questions about this Linux laptop's hardware to tools.
Tools:
{menu}
Recent conversation:
{history}
Question: {question}
Reply ONLY with a JSON list of tool names needed, e.g. ["cpu_info"]. Use [] if none are needed.""")
    try:
        names = json.loads(re.search(r"\[.*?\]", text, re.S).group())
    except Exception:
        return []
    return [n for n in names if n in AVAILABLE]   # validate against the allow-list

def call_tool(name):
    if name in CACHE:
        return CACHE[name]
    try:
        CACHE[name] = AVAILABLE[name][0]()
    except Exception as e:
        CACHE[name] = {"error": str(e)}
    return CACHE[name]

def main():
    print("Hardware Q&A Assistant. Type 'exit' to quit.")
    print("Available tools:", list(AVAILABLE), "| Missing on this system:", MISSING)
    history = []
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        tools = pick_tools(q, "\n".join(history[-6:]))
        print(f"  [tools used: {tools}]")
        data = {t: call_tool(t) for t in tools}
        answer = llm(f"""You are a Linux hardware assistant.
Answer ONLY from the data below. If the data does not contain the answer, say
"I can't determine that from the system data" and say what is missing. Never guess specs.
If a tool returned an error, explain that clearly and what it means for the answer.
Tools unavailable on this machine: {MISSING}
Previously collected data: {json.dumps({k: v for k, v in CACHE.items()})}
Conversation so far:
{chr(10).join(history[-6:])}
User question: {q}
Give a short, plain-language answer.""")
        print("\nAssistant:", answer.strip())
        history += [f"User: {q}", f"Assistant: {answer.strip()}"]

if __name__ == "__main__":
    main()
