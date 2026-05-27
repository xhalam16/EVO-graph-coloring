name=$1

zip -r $name.zip src/ prezentace.pdf data/ results/ readme.txt requirements.txt -x "*.DS_Store" -x "*/__pycache__/*" -x "src/run_tuning.py"
