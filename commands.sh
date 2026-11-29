 deepfense train --config .\models\ASV19_WavLM_Nes2Net_NoAug_Seed42/config.yaml 

 #from the repository root directory

  python .\simple.infer.py "C:\Users\91991\Downloads\sample-speech-1m.wav" `         
>>     --config .\models\ASV19_WavLM_Nes2Net_NoAug_Seed42\config.yaml `
>>     --checkpoint .\models\ASV19_WavLM_Nes2Net_NoAug_Seed42\best_model.pth `
>>     --device cpu `
>>     --verbose