"""Unpaired reference/render diagnostics, not a sim-to-real performance score."""
import argparse
import json
from pathlib import Path
import numpy as np
import OpenImageIO as oiio
from analyze_reference import read_image,measure,write_image
from jpeg_profile import inspect_jpeg,same_encoding

ROOT=Path(__file__).resolve().parent

FONT={
 'A':'01110/10001/10001/11111/10001/10001/10001','B':'11110/10001/10001/11110/10001/10001/11110',
 'C':'01111/10000/10000/10000/10000/10000/01111','D':'11110/10001/10001/10001/10001/10001/11110',
 'E':'11111/10000/10000/11110/10000/10000/11111','F':'11111/10000/10000/11110/10000/10000/10000',
 'G':'01111/10000/10000/10111/10001/10001/01111','H':'10001/10001/10001/11111/10001/10001/10001',
 'I':'11111/00100/00100/00100/00100/00100/11111','J':'00111/00010/00010/00010/10010/10010/01100',
 'K':'10001/10010/10100/11000/10100/10010/10001','L':'10000/10000/10000/10000/10000/10000/11111',
 'M':'10001/11011/10101/10101/10001/10001/10001','N':'10001/11001/11001/10101/10011/10011/10001',
 'O':'01110/10001/10001/10001/10001/10001/01110','P':'11110/10001/10001/11110/10000/10000/10000',
 'Q':'01110/10001/10001/10001/10101/10010/01101','R':'11110/10001/10001/11110/10100/10010/10001',
 'S':'01111/10000/10000/01110/00001/00001/11110','T':'11111/00100/00100/00100/00100/00100/00100',
 'U':'10001/10001/10001/10001/10001/10001/01110','V':'10001/10001/10001/10001/10001/01010/00100',
 'W':'10001/10001/10001/10101/10101/10101/01010','X':'10001/10001/01010/00100/01010/10001/10001',
 'Y':'10001/10001/01010/00100/00100/00100/00100','Z':'11111/00001/00010/00100/01000/10000/11111',
 '9':'01110/10001/10001/01111/00001/00001/01110','5':'11111/10000/10000/11110/00001/00001/11110',
 '+':'00000/00100/00100/11111/00100/00100/00000','/':'00001/00001/00010/00100/01000/10000/10000'}


def draw_label(sheet,y,text):
    for i,ch in enumerate(text.upper()):
        for row,bits in enumerate(FONT.get(ch,'').split('/')):
            for col,bit in enumerate(bits):
                if bit=='1':sheet[y+row*2:y+row*2+2,10+i*12+col*2:12+i*12+col*2]=235


def main():
    parser=argparse.ArgumentParser();parser.add_argument('dataset',type=Path);args=parser.parse_args()
    dataset=args.dataset.resolve()
    records=[json.loads(line) for line in (dataset/'labels.jsonl').read_text(encoding='utf-8').splitlines()]
    reference=json.loads((ROOT/'calibration/reference_analysis.json').read_text(encoding='utf-8'))
    measurements=[measure(read_image(dataset/r['files']['image'])) for r in records]
    def med(key):return float(np.median([r[key] for r in measurements if r[key] is not None]))
    report={'reference_count':reference['reference_count'],'synthetic_count':len(records),
            'jpeg_matches':sum(same_encoding(inspect_jpeg(dataset/r['files']['image']),reference['jpeg']) for r in records),
            'real_neutral_rgb':reference['neutral_rgb_median'],'synthetic_neutral_rgb':np.median([r['neutral_rgb'] for r in measurements],axis=0).tolist(),
            'real_edge_width_px':reference['edge_width_10_90_px_median'],'synthetic_edge_width_px':med('edge_width_10_90_px'),
            'real_noise_proxy_dn':reference['flat_noise_sigma_dn_median'],'synthetic_noise_proxy_dn':med('flat_noise_sigma_dn'),
            'interpretation':'Unpaired scenes/poses/lighting. Metrics diagnose output appearance, not camera calibration, pixel correspondence, or real driving accuracy.'}
    out=ROOT/'calibration';(out/'quality_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    candidates=[r for r in records if r['scenario']=='on_track']
    chosen=[candidates[i] for i in np.linspace(0,len(candidates)-1,4).astype(int)]
    real=sorted((ROOT.parent/'dataset_xy_test').glob('*.jpg'))
    reals=[real[i] for i in np.linspace(0,len(real)-1,4).astype(int)]
    sheet=np.full((3*256,4*224,3),24,np.uint8)
    for i,(r,path) in enumerate(zip(chosen,reals)):
        sheet[32:256,i*224:(i+1)*224]=read_image(path)
        sheet[288:512,i*224:(i+1)*224]=read_image(dataset/r['files'].get('clean_image',r['files']['image']))
        sheet[544:768,i*224:(i+1)*224]=read_image(dataset/r['files']['image'])
    for y,text in ((8,'REAL CAMERA / DIFFERENT POSES'),(264,'SYNTHETIC / FISHEYE BEFORE CAMERA RESPONSE'),(520,'SYNTHETIC / FISHEYE + CAMERA RESPONSE + JPEG 95')):
        draw_label(sheet,y,text)
    write_image(out/'camera_comparison.jpg',sheet)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
