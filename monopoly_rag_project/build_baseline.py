"""Reproducible local BM25 baseline; standard library only."""
import re, json, csv, hashlib
from pathlib import Path
import fitz
from bm25 import tokenize, query_tokens, bm25_search, TOP_K, K1, B

BASE=Path(__file__).resolve().parent
PDF=BASE/'data'/'00009.pdf'
from segmentation import split_page_text, CHUNK_SIZE, CHUNK_OVERLAP

def split_text(text):
    """Совместимость со старым именем; используется единый модуль segmentation.py."""
    return split_page_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

def main():
    sha=hashlib.sha256(PDF.read_bytes()).hexdigest()
    records=[]
    with fitz.open(PDF) as pdf:
        for page_no,page in enumerate(pdf,1):
            txt=re.sub(r'[ \t]+',' ',page.get_text('text'))
            txt=re.sub(r'\n{3,}','\n\n',txt).strip()
            for j,ch in enumerate(split_text(txt)):
                if ch.strip(): records.append({'text':ch,'metadata':{'source':'00009.pdf','page':page_no,'chunk_index':j,'chunk_id':f'p{page_no}_c{j}','corpus_sha256':sha}})
    (BASE/'corpus.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    # Persist the lexical index inputs so the retrieval experiment is reproducible.
    lexical_index={'method':'custom_bm25','k1':1.5,'b':0.75,'top_k':TOP_K,
                   'corpus_sha256':sha,'documents':[{'chunk_id':r['metadata']['chunk_id'],
                   'page':r['metadata']['page'],'tokens':tokenize(r['text'])} for r in records]}
    (BASE/'bm25_index.json').write_text(json.dumps(lexical_index,ensure_ascii=False),encoding='utf-8')
    questions=[
('Как определяется порядок первого хода?','3',1),
('Что происходит, когда игрок останавливается на свободной собственности?','4',1),
('Что происходит, если игрок не покупает свободную собственность?','4',1),
('Как определяется арендная плата за объект без построек?','4',1),
('Как меняется арендная плата при наличии домов?','4;6',1),
('Какие условия должны быть выполнены для строительства дома?','6',1),
('В каком порядке разрешается строить дома в цветовом наборе?','6',1),
('Когда игрок может построить отель?','6',1),
('Какие ограничения действуют на количество домов и отелей?','6',1),
('Как поступить при нехватке домов в Банке?','6',1),
('Как работает залог незастроенной собственности?','7',1),
('Как игрок может выкупить заложенное имущество?','7',1),
('Что происходит при попадании на поле подоходного налога?','5',1),
('Какие варианты оплаты подоходного налога описаны?','5',1),
('Что происходит при попадании на поле «Шанс»?','4;5',1),
('Что происходит при попадании на поле «Общественная казна»?','4;5',1),
('Как поступить с картой «Бесплатно освободиться из тюрьмы» после использования?','5',1),
('Что происходит при пересечении поля GO?','4',1),
('При каких обстоятельствах игрок попадает в тюрьму?','5',1),
('Какими способами игрок может выйти из тюрьмы?','5',1),
('Можно ли получать арендную плату, находясь в тюрьме?','5',1),
('Что происходит при повторном броске одинаковых значений кубиков?','3',1),
('Что происходит при третьем подряд дубле?','3',1),
('Какая собственность может продаваться между игроками?','7',1),
('Какие условия указаны для продажи собственности из цветовой группы с постройками?','7',1),
('Когда игрок признаётся банкротом?','8',1),
('Кому передаётся имущество обанкротившегося игрока, если долг перед другим игроком?','8',1),
('Как определяется победитель партии?','8',1),
('Какое правило инструкция устанавливает для жетона телепортации?','',0),
('Разрешает ли инструкция отменить уже выполненный ход?','',0),
('Содержит ли этот документ полный текст всех карточек «Шанс»?','',0),
('Какой порядок передачи собственности указан при продаже заложенного участка?','7',1),
('Можно ли одновременно совершать строительство и частный обмен?','',0),
('Как поступить, если возник спор о правиле, не описанном в инструкции?','',0),
('Какова сумма штрафа за выход из тюрьмы после третьего неудачного броска?','5',1),
('В каких случаях арендная плата не взимается?','4;7',1),
('Что происходит, если игрок должен Банку больше, чем может выплатить?','8',1),
('Какие действия разрешены игроку, пока он находится в тюрьме?','5',1),
('Как проводится аукцион непроданной собственности?','4',1),
('Сколько дополнительных денег получает каждый участник при использовании Speed Die?','1',1),
]
    with (BASE/'tests'/'benchmark.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['question','relevant_pages','relevant_chunk_ids','answerable'])
        for q,p,a in questions: w.writerow([q,p,'',a])
    rows=[]
    with (BASE/'tests'/'benchmark.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    pvals=[]; rvals=[]; mrr=[]; refusal=[]; details=[]
    for row in rows:
        found=bm25_search(row['question'], records, TOP_K)
        pages=set(row['relevant_pages'].split(';'))-{''}
        answerable=row['answerable']=='1'
        if answerable:
            got=[str(records[i]['metadata']['page']) for i,_ in found]
            hits=[x for x in got if x in pages]
            pvals.append(len(hits)/TOP_K)
            rvals.append(len(set(got)&pages)/len(pages))
            rank=next((j+1 for j,x in enumerate(got) if x in pages),None)
            mrr.append(0 if rank is None else 1/rank)
        else:
            refusal.append(1 if not found else 0)
        details.append({
            'question':row['question'], 'answerable':answerable,
            'gold_pages':sorted(pages),
            'retrieved':[{'page':records[i]['metadata']['page'],
                          'chunk_id':records[i]['metadata']['chunk_id'],
                          'score':round(score,5)} for i,score in found]
        })
    metrics={
        'method':'BM25 with manually curated Russian-to-English query-term expansion (shared standard-library implementation)',
        'corpus_sha256':sha, 'pdf_pages':8, 'chunks':len(records), 'top_k':TOP_K,
        'questions_total':len(rows), 'answerable_questions':len(pvals),
        'unanswerable_questions':len(refusal),
        'precision_at_5':sum(pvals)/len(pvals), 'recall_at_5':sum(rvals)/len(rvals),
        'mrr_at_5':sum(mrr)/len(mrr),
        'correct_refusal_rate_retrieval':sum(refusal)/len(refusal) if refusal else None,
        'note':'Precision@5 uses fixed denominator k=5 (missing result slots count as non-relevant). Page-level relevance; metrics measure retrieval only, not generated answer correctness. Because the source PDF is English and benchmark questions are Russian, the lexical baseline uses a small documented bilingual query-expansion dictionary; this is not plain BM25 and is not a substitute for multilingual BGE-M3. Unanswerable rows are treated as correct only when retrieval returns no positive-score chunk.'
    }
    (BASE/'baseline_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    (BASE/'baseline_results.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    print('sample results:')
    for item in details[:10]:
        print(item['question'], item['gold_pages'],
              [(x['page'],x['score']) for x in item['retrieved']])
if __name__=='__main__': main()
