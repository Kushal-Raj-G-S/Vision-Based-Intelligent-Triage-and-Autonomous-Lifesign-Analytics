"""Run a script in-process at full speed: python research/run_full.py script.py args..."""
import runpy, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fullspeed; fullspeed.on()
sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0]))); runpy.run_path(sys.argv[0], run_name="__main__")
