"""Build the standalone V9 notebook from the project sources."""
import json
import re
from pathlib import Path
import nbformat as nb


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src' / 'avito_price'
NOTEBOOKS = ROOT / 'notebooks'


def standalone(name):
    """Kaggle runs the embedded modules as sibling scripts, outside the package."""
    source = (SRC / f'{name}.py').read_text(encoding='utf8')
    return re.sub(r'(?m)^([ \t]*from )\.(?=\w+ import )', r'\1', source)


def original(name):
    return json.loads((NOTEBOOKS / 'archive' / f'kaggle_{name}.ipynb').read_text(encoding='utf8'))


def build(output=NOTEBOOKS / 'kaggle_v9.ipynb'):
    cells=[]
    def section(title,source):
        cells.append(nb.v4.new_markdown_cell('## '+title))
        cells.append(nb.v4.new_code_cell(source.strip()))
    cells.append(nb.v4.new_markdown_cell(
        '# Авито · извлечение цены торга · V9\n'
        'Подключите один архив или каталог с тремя CSV. Нужны GPU и Internet. '
        'Итоговый файл — `/kaggle/working/answer.csv`. Исходные чаты остаются в приватном наборе.'))
    section('1. Входные данные и зависимости',
            ''.join(original('avito')['cells'][0]['source'])+"""
import torch
assert torch.cuda.is_available(), 'Для полного обучения подключите GPU'
print(torch.cuda.get_device_name())
def run(*args):
    subprocess.run([sys.executable,'-u',args[0],DATASET,*args[1:]],cwd=work,check=True)
""")
    modules='evaluate candidates transformer neural_rank services_rules tune_weights fusion_v6 compare_llm hybrid_v9 llm dora'.split()
    section('2. Код проекта', '\n'.join(
        f"(work/'{name}.py').write_text({standalone(name)!r}, encoding='utf8')"
        for name in modules))
    section('3. Кандидаты, CatBoost и RuBERT-tiny2',
            "run('candidates.py','--expanded')\nrun('transformer.py')")
    for title,name in [('4. RuBERT-base','base'),('5. RuRoBERTa-large','large')]:
        section(title,''.join(original(name)['cells'][-1]['source']))
    section('6. Ранжирование и выбор спорных диалогов',"""
run('neural_rank.py')
selector = '''
from compare_llm import *
v,t=[read(sys.argv[1],s) for s in ('val','test')]
models=[json.loads(Path(s+'.json').read_text(encoding='utf8'))
        for s in ('expanded','transformer','strong','large','neural')]
v5=decode(v+t,models[0],encode(models[:4]),CONFIG)
print(' '.join(str(i) for i,(r,x,d) in enumerate(zip(v+t,v5,models[-1],strict=True)) if chosen(r,x,d)))
'''
ids=subprocess.check_output([sys.executable,'-c',selector,DATASET],cwd=work,text=True).strip()
print('Диалогов для Qwen',len(ids.split()))
""")
    section('7. Qwen и адаптер DoRA', "run('llm.py',ids)\nrun('dora.py',ids)")
    section('8. Выбор по категориям и проверка CSV',"""
run('hybrid_v9.py')
(work/'answer.csv').write_bytes((work/'answer_v9.csv').read_bytes())
subprocess.run([sys.executable,'evaluate.py',DATASET,'test','answer.csv'],cwd=work,check=True)
""")
    book=nb.v4.new_notebook(cells=cells,metadata=original('avito')['metadata'])
    for i,cell in enumerate(cells):
        cell.id=f'v9-{i:02d}'
        if cell.cell_type=='code':
            compile(cell.source,cell.id,'exec')
    nb.validate(book)
    nb.write(book, output)


if __name__=='__main__':
    build()
