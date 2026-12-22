---
titolo_ricerca: "Context engineering: costruire la finestra del modello"
descrizione: "Come si monta il contesto di un'applicazione LLM entro un budget:
  le quattro mosse, i modi in cui si guasta e il PRP per scriverlo una volta
  sola."
---
# Context engineering: la finestra come sistema

Se potessimo aprire una delle applicazioni che le aziende costruiscono attorno
a un modello, e leggere il testo che il modello riceve a ogni richiesta,
scopriremmo che quasi nessuna parte di quel testo è stata scritta da una
persona alla tastiera. In testa c'è il *system prompt*, cioè le istruzioni
generali che il programma premette sempre alla richiesta: è il messaggio
*system* descritto nella {doc}`sezione sul prompt engineering
<prompt-engineering>`. Seguono alcuni esempi già svolti, conservati in un
archivio e recuperati perché somigliano al caso in esame. C'è poi una parte di
un manuale, la pagina che serve per questa domanda e non le altre mille: il
programma la recupera in quel momento, perché il manuale intero non
entrerebbe mai nella finestra. C'è il riassunto degli scambi precedenti,
necessario perché il modello non ricorda nulla da una richiesta all'altra. C'è
il risultato dell'ultima operazione che il modello ha chiesto al programma di
eseguire, come una ricerca sul web, un calcolo o una domanda a un archivio. In
fondo, per ultima, c'è la breve frase dell'utente.

La frase dell'utente è quindi solo la punta dell'iceberg. Sotto c'è tutto il
carico che il programma ha costruito, il *payload*. Il lavoro di costruirlo ha
preso il nome di **context engineering**, un termine che Karpathy ha rilanciato
pubblicamente nel 2025 {cite}`karpathy2025context`. Con il nome nuovo cambia
l'oggetto del lavoro: non si cura più la singola frase, ma l'intero contesto
che riempie la finestra a ogni passo.

Cole Medin, che costruisce applicazioni di questo tipo, riassume con uno slogan
l'idea che la finestra intera vada progettata come un sistema
{cite}`medin2025contextintro`. Il prompt engineering si occupa di formulare con
abilità una richiesta; il context engineering è invece un sistema completo,
fatto di documentazione, esempi, regole, schemi da seguire e prove di collaudo.
Fra i due, secondo Medin, c'è la stessa differenza che passa fra un *post-it* e
una sceneggiatura: il post-it dice in una riga che cosa fare, mentre la
sceneggiatura dà a ogni scena il contesto necessario per recitarla bene. È
l'opinione di chi costruisce questi sistemi, non un risultato misurato.

La {doc}`sezione sul contesto come interfaccia </Agenti/context-engineering>`
ha esaminato la finestra di un agente: quanto spazio vi occupano gli strumenti
e la traccia, quanto costa riempirla, dove si conservano i ricordi che non vi
entrano. Qui il contesto si considera invece nel suo insieme. Vedremo come lo
si può pensare, attraverso una scala di complessità; come lo si monta entro un
budget; quali mosse lo governano; in quali modi si guasta; e come lo si
trasforma in una procedura ripetibile.

## Una scala di complessità: dagli atomi agli organi

Il primo passo è farsi un'idea di *quanto* sia complesso il contesto che
stiamo montando. David Kim, in una raccolta di appunti pubblicata su GitHub
{cite}`kim2025contextengineering`, propone una metafora presa dalla biologia.
Come la materia vivente cresce in complessità dagli atomi fino agli organismi,
così il contesto cresce da una singola istruzione fino a interi sistemi di
componenti che collaborano. È una metafora didattica, utile per ordinare le
idee, e non una classificazione scientifica: la useremo come tale, e soltanto
per i gradini che oggi si mettono in pratica.

`````{tab} Elementare

Un essere vivente è costruito a strati. Alla base ci sono gli **atomi**, i
pezzi più piccoli: nel contesto, un atomo è una singola regola, come «rispondi
in italiano». Se metti insieme più atomi ottieni una **molecola**: l'istruzione
accompagnata da due o tre esempi che mostrano che cosa intendi. Un gradino più
su ci sono le **cellule**, che aggiungono la memoria. Una cellula, a differenza
di una molecola, conserva qualcosa da un momento all'altro; allo stesso modo il
sistema si ricorda chi sei da un messaggio all'altro. Le cellule si organizzano
in **organi**, cioè in lavori a più passi divisi fra più parti. A questo
livello il modello può chiedere al programma di fare qualcosa al posto suo
(cercare, calcolare, aprire un archivio) e poi usarne il risultato. La scala di
Kim ha altri due gradini. Sopra gli organi Kim mette gli schemi di ragionamento
da riusare, come «scomponi il problema» o «verifica il risultato». In cima
mette l'idea di trattare il contesto come un tutto continuo, invece che come un
insieme di pezzi distinti; per ora, però, questa è un'idea di ricerca e non uno
strumento.

Della biologia ci serve solo un'idea: il contesto non è tutto uguale. Ce n'è
di semplice come un atomo e di complesso come un corpo intero, e il gradino in
cui si trova dice dove intervenire quando qualcosa va storto. Se il compito sta
al livello degli atomi, per rimediare basta riscrivere la frase; se sta al
livello degli organi, l'unico rimedio è decidere meglio che cosa entra nel
contesto e che cosa ne esce a ogni passo.

`````

`````{tab} Superiore

Letta dal basso verso l'alto, la scala ordina in una progressione ciò che il
contesto deve contenere e coordinare:

| Livello | In pratica | Cosa mette nel contesto |
|---|---|---|
| Atomi | singola istruzione | un vincolo, una direttiva isolata |
| Molecole | *few-shot* | istruzione + esempi svolti (condizionamento) |
| Cellule | memoria / stato | informazione che persiste tra i turni |
| Organi | flussi a più passi | passi coordinati, sotto-agenti, *tool use* |


I quattro livelli corrispondono a pratiche consolidate. Gli esempi *few-shot*
sono lo stesso condizionamento descritto nella {doc}`sezione sul prompt
engineering <prompt-engineering>`; la memoria persistente, gli strumenti e la
divisione del lavoro fra più agenti appartengono alla materia degli agenti. La
scala della fonte comprende altri due livelli. Il quinto, i «sistemi neurali»,
raccoglie gli strumenti cognitivi, cioè schemi di ragionamento inseriti nel
contesto, e ha alle spalle almeno una misura, quella di Ebouky e colleghi, che
si incontra parlando del PRP. Il sesto modella il contesto come un campo
continuo e finora non ha né una definizione operativa né una misura; per
questo resta fuori dalla trattazione.

`````

Oltre a mettere ordine fra le idee, la scala [indica anche dove concentrare lo
sforzo]{.pt-matita}. Un compito semplice si colloca negli atomi e nelle
molecole, e lì basta un buon prompt. Un agente si colloca negli organi, e lì
il collo di bottiglia diventa la gestione dei testi che entrano nella finestra
e ne escono a ogni passo, più che la formulazione della frase.

## Montare il contesto dentro un budget

La finestra è un budget: ogni token che vi entra ha un costo in memoria, in
tempo di attesa e in denaro, come mostra il calcolo della {doc}`sezione sul
contesto come interfaccia </Agenti/context-engineering>`. Prima di decidere che
cosa farvi entrare, però, bisogna sapere in quali punti il modello legge bene.
C'è infatti un fatto che va contro l'intuizione: anche quando lo spazio ci
sarebbe, riempirlo può peggiorare la risposta. Nelson Liu e colleghi lo hanno
misurato in un articolo dal titolo eloquente, *Lost in the Middle*
{cite}`liu2024lost`: [i modelli usano bene l'informazione che sta all’inizio e
alla fine del contesto, e trascurano quella sepolta in mezzo]{.pt-matita}.

`````{tab} Elementare

Sulla tua scrivania, davanti a te, entra solo un certo numero di fogli: quelli
in più finiscono nel cassetto, e li dimentichi. C'è poi un secondo effetto,
più sottile, che conosce chiunque abbia studiato: davanti a una pila di fogli,
l'occhio si posa sul primo e sull’ultimo. Quelli in mezzo li sfogli
distrattamente, e più la pila cresce, più quella parte centrale si allarga. Se
l'informazione che conta sta lì, rischi di non «vederla» anche se ce l'hai
sotto il naso. Finisci allora per rispondere come se quella pila non l'avessi
mai avuta, e a volte anche peggio, come se i fogli scorsi in fretta ti
avessero confuso invece di aiutarti. Questo vale per te alla scrivania e,
sorprendentemente, vale anche per il modello: il posto peggiore in cui mettere
l'informazione importante è il centro di un contesto lungo.

`````

`````{tab} Superiore

Liu e colleghi {cite}`liu2024lost` fanno variare la posizione del documento che
contiene la risposta all'interno di un contesto di 10, 20 o 30 documenti, e
misurano l'accuratezza in funzione di quella posizione. I modelli esaminati
sono GPT-3.5-Turbo, Claude 1.3 e due modelli aperti (MPT-30B-Instruct e
LongChat-13B). La curva non è piatta, ma ha una forma a U. Detta $j$ la
posizione del documento rilevante su $n$ documenti totali, l'accuratezza è
massima agli estremi ($j = 1$ e $j = n$) e cala vistosamente verso il centro
($j \approx n/2$). Lo stesso andamento compare, per una parte dei modelli, in
un secondo compito, sintetico, in cui si chiede di recuperare il valore
associato a una chiave. Con venti o trenta documenti e l'informazione a metà
contesto, GPT-3.5-Turbo scende sotto il suo risultato a libro chiuso, cioè
senza alcun documento in ingresso, che su quella prova vale il $56{,}1\%$.
Il calo si accentua man mano che il contesto si allunga. Si
tratta di misure su modelli del 2023: quanto pesi la posizione dipende dal
modello, mentre il calo con la lunghezza del contesto si ritrova anche nel
*context rot* descritto da Anthropic nel 2025 {cite}`anthropic2025context`. Ne
seguono due conseguenze pratiche. La prima è che allungare il
contesto ha un costo: più passaggi si inseriscono, più è probabile che quello
giusto finisca in una zona cieca. La seconda è che l'ordine conta. Se
recuperiamo dei passaggi, ad esempio con un sistema RAG, e ne conosciamo la
rilevanza stimata, conviene collocare i più importanti in testa o in coda, e
non nella zona centrale del contesto.

`````

Il budget e la curva a U si combinano in un unico pezzo di codice. Il
programma che a ogni passo mette insieme il testo da inviare al modello si
chiama **montatore del contesto** (*context builder*): è il punto in cui le
decisioni sul budget e sull'ordine diventano righe di codice da eseguire.

`````{tab} Elementare

Preparare il contesto è come fare la valigia con un limite di peso. Alcune
cose non si discutono, come i documenti e i biglietti, ed entrano comunque.
Per il resto non provi tutte le combinazioni possibili di oggetti da mettere
dentro e da lasciare fuori, perché sono troppe e il taxi ti aspetta sotto
casa. Procedi invece per ordine di importanza finché c'è spazio: prima
l'indispensabile, poi ciò che è molto utile e, fra due cose ugualmente utili,
quella che pesa meno. Ciò che non entra resta a casa.

Se un oggetto quasi ci sta, a volte ne porti solo una parte, sapendo che è un
compromesso poco riuscito: mezzo maglione non tiene caldo, così come mezza
frase non dice niente.

Se sai che chi aprirà la valigia guarderà per primi gli oggetti in cima e
quelli sul fondo, e rischia di non vedere quelli sepolti in mezzo, metti le
cose importanti alle due estremità. Il montatore del contesto prepara
la valigia del modello: gli elementi obbligatori entrano sempre, il resto
entra in ordine di priorità finché il budget non è esaurito, e l'elemento più
prezioso non sta mai nel mezzo.

`````

`````{tab} Superiore

Si tratta, in piccolo, di un problema dello **zaino** (*knapsack*): occorre
scegliere il sottoinsieme di passaggi che massimizza la rilevanza totale
$\sum_i r_i$, con il vincolo che la somma dei costi in token $\sum_i c_i$ non
superi il budget disponibile; il system prompt e la domanda sono pre-allocati
come costi fissi. Con $n$ passaggi e un budget di $B$ token, lo zaino 0/1 si
risolve senza approssimazioni con la programmazione dinamica in $O(nB)$. Il
costo è pseudo-polinomiale, e resta praticabile per qualche decina di
passaggi e budget di decine di migliaia di token. In pratica si usa spesso
un'euristica greedy, che considera i passaggi in ordine di rilevanza
decrescente e li accetta finché entrano, con due raffinamenti.

Il primo raffinamento consiste nel troncare l'ultimo passaggio che supera il
budget, in modo che riempia lo spazio residuo invece di essere scartato del
tutto. È un raffinamento discutibile: un troncamento a metà frase occupa token
e restituisce un frammento che non afferma niente. Per questo spesso conviene
tagliare al confine di una frase, e scartare il passaggio se non ne resta
almeno una intera.

Il secondo raffinamento riguarda l'ordine dei passaggi scelti, che non
conviene disporre semplicemente per rilevanza crescente. La curva di Liu e
colleghi è una U: l'informazione si legge bene all'inizio *e* alla fine. Una
disposizione per rilevanza crescente sfrutterebbe quindi un estremo solo, e
lascerebbe l'altro, quello di apertura, al passaggio peggiore. La disposizione
che segue la curva è invece a V: i due passaggi migliori ai due estremi, e i
meno rilevanti sepolti nel mezzo, dove perderli fa meno danno. Quale dei due
estremi spetti al passaggio migliore la curva non lo dice; nel montatore del
contesto il più rilevante va in fondo, a ridosso della domanda, e il secondo
in testa. Nelle librerie di RAG questo riordino prende il nome di
*long-context reorder*.


Una volta ammesso il troncamento, lo zaino è diventato frazionario. Per
questo problema l'ottimo si ottiene con una scelta greedy che ordina i
passaggi per **densità** $r_i / c_i$ (rilevanza per token), e non per la sola
rilevanza $r_i$. Nello zaino 0/1, senza troncamento, il migliore fra la
soluzione greedy per densità e il singolo passaggio di rilevanza massima fra
quelli con $c_i \le B$ garantisce almeno metà dell'ottimo. Il troncamento
stesso, però, richiede un'avvertenza: lo zaino frazionario assume che mezzo
oggetto valga mezzo valore, mentre mezza frase non afferma mezza cosa, e la
garanzia di ottimalità vale quindi sul modello dello zaino, non sul contesto.
Sui numeri dell'esempio in Python i due criteri scelgono gli stessi passaggi,
ma la regola usata, che ordina per sola rilevanza, non è quella che il modello
dello zaino richiederebbe. Alla base di tutto c'è infine un'ipotesi, che la
rilevanza totale sia la somma delle singole rilevanze, e i passaggi ridondanti
la smentiscono: due passaggi quasi uguali non valgono il doppio di uno. Da
questo problema nasce il criterio della *maximal marginal relevance* (MMR).

`````

Il montatore del contesto si può scrivere in Python puro, senza librerie,
approssimando il numero di token con il numero di parole, così che il
meccanismo resti interamente visibile. Nel budget, però, entrano anche i
marcatori che il montaggio aggiunge, come `[fonte 0.95]`: sono testo che il
modello legge, e vanno contati come tutto il resto.

```python
# Un "context builder": dato un budget di token, assembla il prompt
# scegliendo i passaggi piu' importanti, troncando o scartando il resto,
# e collocando il pezzo piu' rilevante IN FONDO (contro il "lost in the middle").

def conta_token(testo):
    """Stima i token contando le parole: grezza, e per l'italiano sta sotto."""
    return len(testo.split())

# System prompt e domanda sono obbligatori: entrano sempre, non si toccano.
system_prompt = (
    "Sei un assistente che risponde citando solo i passaggi forniti. "
    "Se l'informazione non c'e', dillo."
)
domanda = "In che anno e' stato pubblicato il paper sui Transformer?"

# I passaggi recuperati, ciascuno con una rilevanza (piu' alta = piu' utile).
passaggi = [
    (0.95, "Il paper 'Attention Is All You Need' introduce i Transformer nel 2017."),
    (0.20, "Le reti convoluzionali dominarono la visione artificiale negli anni 2010."),
    (0.60, "L'architettura Transformer abbandona la ricorrenza in favore dell'attenzione."),
    (0.10, "Il primo modello GPT fu addestrato su un corpus di libri."),
    (0.75, "L'attenzione scaled dot-product e' il cuore del Transformer."),
]


def riga_fonte(punteggio, testo, troncato=False):
    """La riga come finira' nel prompt. Il marcatore e' testo anche lui:
    entra nella finestra, quindi si paga e va contato."""
    return f"[fonte {punteggio:.2f}{' (troncata)' if troncato else ''}] {testo}"


COSTO_MARCATORE = conta_token(riga_fonte(0.0, "", troncato=True))


def costruisci_contesto(system_prompt, passaggi, domanda, budget):
    """Assembla un prompt che sta nel budget di token.
    Obbligatori: system prompt e domanda. I passaggi entrano per rilevanza
    decrescente finche' c'e' spazio; l'ultimo che sfora viene troncato; la
    disposizione finale e' a V, il migliore in fondo e il secondo in testa."""
    coda = f"Domanda: {domanda}"
    residuo = budget - conta_token(system_prompt) - conta_token(coda)
    if residuo < 0:
        raise ValueError("budget insufficiente perfino per system prompt e domanda")

    ordinati = sorted(passaggi, key=lambda p: p[0], reverse=True)
    scelti = []  # (punteggio, testo, troncato?), gia' per rilevanza decrescente
    for punteggio, testo in ordinati:
        costo = conta_token(riga_fonte(punteggio, testo))
        if costo <= residuo:                          # ci sta intero
            scelti.append((punteggio, testo, False))
            residuo -= costo
        elif residuo >= COSTO_MARCATORE + 2:          # non ci sta: lo tronco
            quante = residuo - COSTO_MARCATORE - 1    # -1 per il segno di taglio
            troncato = " ".join(testo.split()[:quante]) + " …"
            scelti.append((punteggio, troncato, True))
            residuo -= conta_token(riga_fonte(punteggio, troncato, True))
            break
        # altrimenti lo scarto e provo il prossimo (piu' corto o meno rilevante)

    # "lost in the middle": la curva e' a U, si legge bene all'inizio E alla
    # fine. Disposizione a V: il migliore in coda (a ridosso della domanda),
    # il secondo in testa, i peggiori sepolti nel mezzo.
    testa, fondo = [], []
    for n, scelto in enumerate(scelti):
        (fondo if n % 2 == 0 else testa).append(scelto)
    corpo = "\n".join(riga_fonte(p, txt, t) for p, txt, t in testa + fondo[::-1])

    prompt = f"{system_prompt}\n\n{corpo}\n\n{coda}"
    return prompt, conta_token(prompt)   # il conto vero, marcatori compresi


BUDGET = 58
prompt, usati = costruisci_contesto(system_prompt, passaggi, domanda, BUDGET)
print(prompt)
print(f"\nToken usati: {usati}/{BUDGET}")

# quanto pesa il montaggio: anche i marcatori [fonte 0.95] sono testo
righe = [r for r in prompt.split("\n") if r.startswith("[fonte")]
testo = (conta_token(system_prompt) + conta_token(f"Domanda: {domanda}")
         + sum(conta_token(r.split("] ", 1)[1]) for r in righe))
print(f"il testo, senza i marcatori: {testo} token; i marcatori: {usati - testo}, "
      f"cioe' il {(usati - testo) / testo:.0%} in piu'")
```

```text
Sei un assistente che risponde citando solo i passaggi forniti. Se l'informazione non c'e', dillo.

[fonte 0.75] L'attenzione scaled dot-product e' il cuore del Transformer.
[fonte 0.60 (troncata)] L'architettura Transformer abbandona la …
[fonte 0.95] Il paper 'Attention Is All You Need' introduce i Transformer nel 2017.

Domanda: In che anno e' stato pubblicato il paper sui Transformer?

Token usati: 58/58
il testo, senza i marcatori: 51 token; i marcatori: 7, cioe' il 14% in piu'
```

L'uscita mostra le decisioni prese dal montatore. Dei cinque passaggi, i due
più rilevanti entrano interi, il terzo viene troncato per riempire l'ultimo
spazio disponibile e i due meno rilevanti restano fuori. Il passaggio
decisivo, quello che contiene l'anno 2017, finisce in fondo, a ridosso della
domanda, e il secondo apre l'elenco. Il frammento troncato, il meno rilevante
dei tre, finisce nel mezzo, dove perderlo pesa meno: tagliato a metà, non
afferma niente ed è la parte meno utile. La disposizione ha così la forma di
una V, con i passaggi più rilevanti ai due estremi, e ricalca la curva a U di
*Lost in the Middle*, alta agli estremi e bassa nel mezzo.

Le ultime due righe dell'uscita mostrano quanto pesano i marcatori. Il contesto
montato conta cinquantotto token, mentre il testo che vi abbiamo inserito,
esclusi i marcatori, ne conta cinquantuno. I sette token di differenza sono i
marcatori come `[fonte 0.95]`, cioè un quattordici per cento in più di quanto
sembrava di aver usato. È il tipo di sforamento che si scopre tardi, quando il
servizio rifiuta la richiesta oppure la risposta si interrompe a metà.

Alla selezione per sola rilevanza manca però un controllo sulla ridondanza. I
passaggi più rilevanti per una stessa domanda tendono a somigliarsi fra loro,
e un budget usato per due passaggi quasi uguali vale quanto mezzo budget. Il
correttivo classico si chiama **maximal marginal relevance** (MMR)
{cite}`carbonell1998use`: a ogni passo non sceglie il passaggio più rilevante,
ma quello che offre il miglior compromesso fra la rilevanza e la novità
rispetto a ciò che è già entrato.

`````{tab} Elementare

Stai preparando una relazione e hai cinque articoli fra cui scegliere, ma
nella pagina ne entrano solo tre. Il primo lo scegli in base alla sola
pertinenza, perché non c'è ancora nessun articolo con cui confrontarlo. Dal
secondo in poi la pertinenza non basta più: un articolo che dice quasi le
stesse cose di quello già scelto non insegna niente di nuovo a chi legge, e lo
spazio che occupa nella pagina è sprecato.

Per questo a ogni articolo si danno due voti: quanto è pertinente alla domanda
e quanto somiglia agli articoli già scelti. Poi si sceglie l'articolo che ha il
primo voto alto e il secondo basso. Se i due voti pesano metà ciascuno, il
valore di un articolo è la metà della sua pertinenza meno la metà della sua
somiglianza. Un articolo con pertinenza $0{,}9$, ma con somiglianza $0{,}9$ con
uno già scelto, vale $0{,}45 - 0{,}45 = 0$; un articolo con pertinenza $0{,}6$,
che non somiglia a nessuno, vale $0{,}3 - 0 = 0{,}3$, e quindi viene scelto
prima dell'articolo più pertinente.

Quanto peso dare a ciascuno dei due voti è un iperparametro, cioè un valore che si
regola a mano. Se tutto il peso va alla pertinenza, si torna a scegliere come
prima, con il rischio che i tre articoli dicano tre volte la stessa cosa.

`````

`````{tab} Superiore

A ogni passo si sceglie il passaggio che massimizza

$$
\lambda \,\mathrm{sim}(d, q) \;-\; (1-\lambda) \max_{d' \in S} \mathrm{sim}(d, d'),
$$

dove $d$ è il passaggio candidato, $q$ la domanda e $S$ l'insieme dei passaggi
già scelti. Il criterio è la somiglianza con la domanda meno la somiglianza con
il più vicino fra i passaggi già scelti, e i due termini sono pesati da un
$\lambda$ compreso fra zero e uno; al primo passo $S$ è vuoto, e quel massimo
si pone uguale a zero. Il secondo termine premia la novità: un passaggio molto
rilevante, ma quasi identico a uno già scelto, cede il posto a uno un po’ meno
rilevante che aggiunge qualcosa. Con $\lambda = 1$ si torna alla sola
rilevanza. La somiglianza è quella dell'archivio vettoriale, cioè il coseno fra
due vettori di rappresentazione, e nella formulazione originale i due
$\mathrm{sim}$ possono essere due misure di somiglianza diverse.

`````

Il montatore del contesto occupa poche decine di righe e non capisce nulla del
testo che mette insieme, ma codifica tre scelte di progetto: che cosa è
obbligatorio, che cosa entra in ordine di priorità e dove va il passaggio più
importante. In un sistema reale la rilevanza viene dalla {doc}`ricerca
nell'archivio </Agenti/rag-avanzato>`. I token si contano con lo stesso
programma che divide il testo in token per quel modello, cioè con il
tokenizzatore: in un testo italiano, dove una parola si divide spesso in più
token, il numero di parole resta parecchio al di sotto del numero vero di
token. Anche le politiche di selezione sono più ricche. Le tre scelte di
fondo, però, restano le stesse.

## Quattro mosse: scrivere, selezionare, comprimere, isolare

Più si sale lungo la scala, più il contesto va amministrato, e non soltanto
scritto. Una suddivisione comoda raccoglie le tecniche in quattro mosse; l'ha
proposta nel luglio 2025 LangChain, uno dei framework già pronti con cui
questi sistemi si costruiscono {cite}`langchain2025context`. Non è l'unica
suddivisione possibile. Le pratiche descritte da Anthropic nel 2025, già
incontrate nella {doc}`sezione sul contesto come interfaccia
</Agenti/context-engineering>` (la compattazione, gli appunti conservati fuori
dalla finestra, i sotto-agenti), organizzano le stesse idee in modo diverso
{cite}`anthropic2025context`. Le quattro mosse di LangChain restano comunque un
buon repertorio di base.

`````{tab} Elementare

Torna la scrivania del capitolo sugli agenti, con il suo foglio di brutta e il
suo schedario, e questa volta alla scrivania siedi tu, al posto del modello.
Sul tavolo entra poca roba, ma accanto hai uno schedario in cui lo spazio non
finisce mai. Con il tavolo e lo schedario puoi compiere quattro azioni.

La prima azione è scrivere fuori: le cose che adesso non ti servono le annoti
e le riponi nello schedario, così liberi il tavolo senza perderle. La seconda
è selezionare: quando ti serve qualcosa, vai a prendere *solo quella cosa*,
invece di rovesciare il cassetto sul tavolo. La terza è comprimere: una lunga
pila di appunti la riscrivi in un riassunto di tre righe, che occupa molto
meno spazio. La quarta è isolare: se il compito è grande, lo dividi e ne
affidi una parte a un collega che ha la *sua* scrivania, così la tua non si
ingombra. Il collega è un'altra copia del modello:
riceve una parte del lavoro e ti restituisce solo il risultato.

Ogni azione ha un suo costo. Ciò che metti nello schedario serve solo se poi
torni a prenderlo; se dal cassetto prendi la cartella sbagliata, lavori su
quella; il riassunto perde dei dettagli, e non ti dice quali; del lavoro del
collega, infine, ti arriva solo il suo riassunto. C'è anche un'abitudine che
ti evita di rileggere: i fogli che non cambiano mai stanno sempre in cima alla
pila, nello stesso ordine. Se la pila comincia con gli stessi fogli di ieri,
quella parte la ritrovi già letta; ma basta infilare in cima un foglio nuovo,
e devi rileggere tutto.

`````

`````{tab} Superiore

Le quattro operazioni:

- **Write**: conservare informazione *fuori* dalla finestra per riusarla in
  seguito, in un file di appunti per gli stati intermedi o in una memoria
  esterna per i fatti a lungo termine. Esempio: l'agente salva su un file il
  piano che sta seguendo, invece di ripeterlo in ogni prompt.
- **Select**: recuperare *dentro* la finestra soltanto ciò che serve al passo
  corrente. Per i documenti è il recupero in-context, che discende dal RAG di
  Lewis e colleghi {cite}`lewis2020retrieval`. Quel lavoro, però, addestrava
  insieme il lato query del retriever e il generatore; teneva invece fissi
  l'encoder dei documenti e l'indice, perché riaddestrare l'encoder avrebbe
  imposto di ricostruire l'indice durante l'addestramento. Qui, al contrario,
  tutti i pesi restano congelati. La stessa mossa serve anche a recuperare la
  memoria giusta o la descrizione dello strumento giusto. Esempio: per una
  domanda sulla fatturazione si inseriscono nel contesto le tre pagine di
  policy pertinenti, non l'intero manuale.
- **Compress**: ridurre i token di ciò che *deve* restare nella finestra, con
  il riassunto progressivo della cronologia o con la potatura delle
  osservazioni prolisse restituite dagli strumenti. Esempio: dopo venti
  scambi, la conversazione diventa un riassunto di poche righe.
- **Isolate**: dividere il contesto fra ambienti separati, come sotto-agenti
  con finestre proprie, sandbox o contesti dedicati. Esempio: un agente
  «ricercatore» e un agente «scrittore», ciascuno con il suo contesto, che
  si scambiano solo il risultato.

Nessuna delle quattro mosse è priva di costi, e ciascuna perde qualcosa a modo
suo. *Write* è utile solo se il testo scritto viene poi riletto. *Select* vale
quanto la ricerca che compie la scelta, e un recupero sbagliato porta nella
finestra il materiale sbagliato. *Compress* perde informazione, e di solito
non sa quale. *Isolate* consuma contesto due volte, nel sotto-agente che deve
rileggere istruzioni e compito e nel riassunto che torna indietro, e la
qualità del risultato dipende da quanto quel riassunto è fedele.

Le forme di memoria descritte nella {doc}`sezione sul contesto degli agenti
</Agenti/context-engineering>` sono le stesse mosse, classificate secondo un
altro criterio: là si guardava dove sta l'informazione, qui che cosa se ne fa.
Il database vettoriale e i fatti strutturati sono *write* quando si archivia e
*select* quando si recupera; il riassunto progressivo, cioè la compattazione,
è *compress*; i sotto-agenti sono *isolate*. La politica di ammissione, che
decide quale parte di quel materiale meriti la finestra a un dato passo, è di
nuovo *select*.

Il montatore del contesto ne esegue due al suo interno: *select*, quando
sceglie i passaggi per rilevanza finché il budget lo consente, e una forma
grezza di *compress*, quando tronca l'ultimo passaggio. Aggiunge poi una scelta
che le quattro mosse non coprono, cioè *dove* collocare ciò che è entrato: il
passaggio migliore va in fondo, a ridosso della domanda, per la curva a U del
*lost in the middle*. Nel montatore manca invece *write*, perché non conserva
niente da un passo all'altro; il loop engineering introdurrà questa mossa sotto
forma di stato salvato su file, che il {doc}`repository come memoria
</Harness/il-repository-come-memoria>` estende a un progetto intero. La quarta
mossa, *isolate*, apre la strada alla progettazione multi-agente e chiama in
causa il {doc}`loop engineering <loop-engineering>`: decidere *quando*
delegare un compito a un sotto-contesto è già una scelta sul ciclo, non sul
singolo messaggio.

L'ordine conta anche per il costo. I fornitori riusano i calcoli eseguiti su
un prefisso del contesto che hanno già visto, a condizione che sia identico
fino all'ultimo token; il meccanismo è lo stesso con cui i motori di
inferenza condividono la KV cache fra richieste che cominciano allo stesso
modo {cite}`zheng2024sglang`. Ne segue una regola di montaggio: in testa va
ciò che non cambia (istruzioni, descrizioni degli strumenti, documenti fissi),
in fondo ciò che cambia a ogni passo. Un'informazione variabile messa in
testa, infatti, invalida la cache di tutto il testo che la segue. I fornitori,
ad esempio Anthropic e OpenAI, offrono questo riuso con il nome di *prompt
caching*, a un prezzo ridotto sul prefisso riletto; tariffe e durate cambiano
da un modello all'altro, e vanno lette nella documentazione corrente.

`````

```{figure} ../figures/context-quattro-mosse.svg
:name: fig-context-quattro-mosse
:alt: "Al centro la finestra di contesto, un riquadro che contiene tre blocchi impilati (istruzioni, cronologia, documenti recuperati) e in fondo lo spazio tratteggiato per la risposta. Quattro frecce numerate: la prima esce verso sinistra, verso un riquadro «memoria esterna» (scrivere); la seconda rientra da lì (selezionare); la terza è un arco che esce dal bordo alto e vi rientra, cioè resta dentro la finestra (comprimere); la quarta esce verso destra, verso un secondo riquadro «un'altra finestra» (isolare)."
:width: 96%

Le quattro mosse, disegnate rispetto al bordo della finestra. Tre lo
attraversano (scrivere e isolare verso fuori, selezionare verso dentro), una
rimpicciolisce il materiale restando dentro, e nessuna delle quattro aggiunge
spazio.
```

Osservate una accanto all'altra, come nella {numref}`fig-context-quattro-mosse`,
[le quattro mosse si rivelano quattro risposte alla stessa
domanda]{.pt-matita}: dove si trova il materiale rispetto al bordo della
finestra. Il materiale può stare fuori e restare recuperabile (scrivere),
stare fuori ed essere riportato dentro un pezzo alla volta (selezionare),
restare dentro in una forma più corta (comprimere), oppure stare fuori ed
essere affidato a qualcun altro, che ha un bordo suo (isolare). La finestra
resta grande com'era; cambia solo il criterio con cui la si riempie.

### Comprimere più di una finestra: riassumere a pezzi

La compressione ha un caso limite: il documento da riassumere è più lungo
della finestra stessa, e il riassunto non si può ottenere con una chiamata
sola. È ciò che accade quando si chiede a un assistente di riassumere un
documento di qualche centinaio di pagine, o un archivio di mail che copre
anni. In questi casi il documento si divide in pezzi, e i modi di ricavarne un
riassunto unico sono due. Il primo è il **riassunto in fila** (*refine*, o
aggiornamento incrementale): un sunto corrente che viene riscritto pezzo dopo
pezzo. Il secondo è il **riassunto ad albero** (*map-reduce*, o fusione
gerarchica): ogni pezzo viene riassunto separatamente, poi i riassunti vengono
riassunti a loro volta, finché ne resta uno solo.

`````{tab} Elementare

Sulla scrivania arriva un fascicolo di duecento pagine, e sul tavolo ne
entrano sei alla volta. Nel primo modo il fascicolo si legge pagina dopo
pagina, tenendo accanto una scheda di mezza pagina. Si leggono le pagine che
entrano sul tavolo e si scrive la scheda; poi si leggono le pagine successive
e si riscrive la scheda, tenendo conto di quella precedente; e così fino in
fondo. La scheda occupa mezza pagina del tavolo, quindi a ogni turno entrano
cinque pagine e mezza di testo nuovo; contando la prima stesura e tutte le
riscritture, la scheda viene scritta trentasette volte. È un lavoro per una
persona sola, perché ogni scheda nuova ha bisogno di quella vecchia, e ciò che
si è letto all’inizio arriva in fondo solo passando attraverso tutte le
riscritture.

Nel secondo modo il fascicolo si divide fra più colleghi, sei pagine ciascuno,
e ognuno restituisce la sua scheda: in tutto trentaquattro schede. Sul
tavolo ne entrano dodici alla volta, perché dodici mezze pagine fanno sei
pagine; le schede si dividono quindi in gruppi di dodici, e in un altro
turno tre colleghi scrivono le schede delle schede. Le tre schede che ne
escono entrano insieme sul tavolo, e un ultimo collega ne ricava la scheda
finale. Il lavoro richiede pochi turni, perché in ogni turno i colleghi
lavorano contemporaneamente, e fra l’inizio del fascicolo e la scheda finale
ci sono pochi passaggi. Lo svantaggio è che ogni collega legge le sue sei
pagine senza sapere che cosa c’era prima: se a pagina 150 ricompare un
personaggio presentato a pagina 3, chi ha la pagina 150 non sa chi sia.

Verrebbe da pensare che la scheda in fila, che si porta dietro tutto il
fascicolo, sia la più coerente, ma non è così. Chi ha messo a confronto i due
modi su cento libri ha contato gli errori di coerenza, come un salto nel
racconto, un fatto importante dimenticato o un'informazione ripetuta: la
scheda in fila ne contiene più del doppio, anche se è più ricca di dettagli.
Poiché viene scritta trentasette volte, ha trentasette occasioni di
sbagliare; i colleghi che non sanno che cosa c'era prima, alla fine, sbagliano
meno.

`````

`````{tab} Superiore

Siano $L$ i token del documento, $w$ i token di testo che una chiamata può
leggere (la finestra, meno le istruzioni e lo spazio riservato alla risposta)
e $s$ la lunghezza di un riassunto. Supponiamo, per semplicità, che questa
lunghezza sia la stessa a ogni livello, qualunque cosa il riassunto condensi.
Se $L \le w$ basta una chiamata sola, che nel lessico di LangChain prende il
nome di *stuff*.

Il riassunto in fila mantiene uno stato, il sunto corrente di al più $s$
token, e a ogni chiamata legge lo stato e $w - s$ token nuovi. Servono quindi
al più $m = \lceil L/(w-s) \rceil$ chiamate, tutte sequenziali. Si tratta di
una ricorrenza con uno stato di dimensione fissa, e ne eredita il
{doc}`collo di bottiglia sequenziale
</NaturalLanguageProcessing/modelli-sequenza>`: l’informazione del primo pezzo
raggiunge l’uscita attraverso $m$ stesure, mentre ogni chiamata vede, in
forma compressa, tutto ciò che la precede.

Il riassunto ad albero esegue $\lceil L/w \rceil$ chiamate indipendenti sui
pezzi (la fase *map*), poi raggruppa i riassunti a $k = \lfloor w/s \rfloor$
per chiamata e ripete l'operazione (la fase *reduce*), finché ne resta uno
solo. Perché l'albero converga serve $k \ge 2$, cioè un riassunto lungo al più
metà del testo che legge. I livelli sono circa
$1 + \lceil \log_k \lceil L/w \rceil \rceil$ e le chiamate in tutto circa
$\lceil L/w \rceil \cdot k/(k-1)$. Il cammino critico, cioè il numero di turni
che non si possono sovrapporre, è pari al numero dei livelli, e cresce quindi
in modo logaritmico invece che lineare. Il limite è simmetrico a quello della
fila: nella fase *map* ogni chiamata vede un pezzo solo, e un riferimento che
attraversa il confine fra due pezzi (un nome introdotto prima, un pronome) lì
non si può risolvere.

È la decomposizione ricorsiva con cui Wu e colleghi hanno riassunto romanzi
interi usando un modello addestrato sul giudizio umano: prima sezioni brevi,
poi riassunti dei riassunti {cite}`wu2021recursively`. Il confronto controllato
fra le due strategie si deve a Chang e colleghi, che hanno esaminato i
riassunti di cento libri usciti di recente, scelti così perché non comparissero
già nei dati di addestramento, con 1193 annotazioni umane. L’aggiornamento
incrementale produce più errori di coerenza, contati su tutte le categorie
insieme (840 segnalati dagli annotatori, contro 353), ma più dettaglio. La
fusione gerarchica dà meno dettaglio e, in rapporto al numero di frasi, fa meno
errori in ogni categoria tranne una, quella delle contraddizioni fra due parti
dello stesso riassunto. Gli annotatori, infine, a volte preferiscono il
compromesso dell’aggiornamento incrementale {cite}`chang2024booookscore`. Il
confine fra i pezzi farebbe prevedere il contrario sulla coerenza, e la misura
lo smentisce. È una misura di qualità, riportata e non rifatta qui; il calcolo
sulle chiamate misura soltanto quante sono e quanto ciascuna deve aspettare le
altre.

`````

Consideriamo un documento di duecentomila token, pezzi da seimila e riassunti
da cinquecento. Il calcolo conta le chiamate delle due strategie, livello per
livello, e i turni che devono aspettarsi l’un l’altro.

```python
from math import ceil

documento = 200_000     # token del documento
pezzo = 6_000           # token di testo letti da una chiamata
sunto = 500             # token del riassunto restituito


def ad_albero(n_token):
    """Chiamate per livello: i pezzi, poi i riassunti raggruppati, fino a uno."""
    livelli = [ceil(n_token / pezzo)]
    while livelli[-1] > 1:
        livelli.append(ceil(livelli[-1] / (pezzo // sunto)))  # k = w // s
    return livelli


def in_fila(n_token):
    """Una chiamata per pezzo, in fila: ognuna legge il sunto e il testo nuovo."""
    return ceil(n_token / (pezzo - sunto))


livelli = ad_albero(documento)
print(f"ad albero: chiamate per livello {livelli}, in tutto {sum(livelli)}, "
      f"turni in fila {len(livelli)}")
print(f"in fila: {in_fila(documento)} chiamate, e altrettanti turni in fila")
letti_albero = documento + sum(livelli[:-1]) * sunto
letti_fila = documento + (in_fila(documento) - 1) * sunto
print(f"token letti in tutto: ad albero {letti_albero}, in fila {letti_fila}")
```

```text
ad albero: chiamate per livello [34, 3, 1], in tutto 38, turni in fila 3
in fila: 37 chiamate, e altrettanti turni in fila
token letti in tutto: ad albero 218500, in fila 218000
```

Il numero di chiamate è quasi lo stesso, trentotto contro trentasette, e i
token letti differiscono di cinquecento su più di duecentomila. Cambia invece
il tempo: [l’albero richiede tre turni, perché le trentaquattro chiamate del
primo livello partono insieme]{.pt-matita}, mentre la fila ne richiede
trentasette, uno dopo l’altro. Cambia anche il percorso che l’informazione del
primo pezzo compie prima di arrivare al riassunto finale: attraversa tre
riassunti nell’albero e trentasette stesure del sunto nella fila.

## Come si guasta un contesto

Un contesto più lungo non è necessariamente un contesto migliore, e molti dei
modi in cui le risposte peggiorano con il procedere del lavoro dipendono da un
contesto che si è degradato. Drew Breunig, che scrive di queste applicazioni,
ne ha proposto un catalogo utile {cite}`breunig2025contexts`, in cui i guasti
ricorrenti sono quattro:

- **L'avvelenamento** (*context poisoning*): un errore, o un'informazione che
  il modello ha inventato di sana pianta (un’allucinazione), entra nel
  contesto e vi rimane. Da quel momento il modello la tratta come un fatto
  acquisito e ci costruisce sopra. È il guasto peggiore, perché si alimenta da
  sé.
- **La distrazione** (*context distraction*): il contesto cresce al punto che
  il modello si concentra su ciò che vi legge e trascura ciò che sapeva già,
  cioè quanto aveva imparato durante l'addestramento. Si perde fra i suoi
  passi precedenti invece di guardare avanti, e nei casi osservati arriva a
  ripetere azioni che aveva già compiuto.
- **La confusione** (*context confusion*): un'informazione inutile, ma
  presente, che il modello usa solo perché la trova lì, e che porta la
  risposta fuori strada. L'esempio di Breunig riguarda l'elenco degli
  strumenti fra cui il modello deve scegliere per rispondere. Un modello
  piccolo, di quelli che girano su un computer normale, davanti a quarantasei
  strumenti non riesce a soddisfare la richiesta; con lo stesso compito e
  diciannove strumenti in elenco la porta a termine.
- **Il conflitto** (*context clash*): parti del contesto che si contraddicono
  fra loro, come due documenti che si smentiscono o il regolamento vecchio
  accanto a quello nuovo. Il modello non sa a quale credere, e la risposta ne
  risente.

`````{tab} Elementare

Il guasto più insidioso è il primo, l'avvelenamento, che funziona come una
diceria. Basta che in un gruppo di persone entri una voce falsa, come «il
negozio chiude alle 18», perché da quel momento tutti la ripetano come vera:
chi arriva dopo la sente già «confermata» da tre persone e non la mette in
dubbio. Nel contesto succede lo stesso. Se al passo tre il modello «decide» per
sbaglio che l'utente si chiama Marco, ai passi quattro, cinque e sei quel Marco
è ormai lì, scritto, e il modello gli parla come se il nome fosse sempre stato
quello giusto: l'errore è diventato una premessa. Per questo, con gli agenti,
conviene ripulire il contesto invece di lasciarlo crescere all'infinito.

Ne deriva un rimedio che si applica in un secondo: quando in una conversazione
il modello comincia a dire cose sbagliate, aprine una nuova invece di
insistere. Se correggi il modello dentro la stessa chat, l'errore resta dov'è,
in mezzo al resto della conversazione, e il modello continua a rileggerlo. Una
chat nuova riparte invece da un foglio bianco, e per chi usa la chat è l'unico
modo di togliere la diceria dal gruppo.

Che un contesto più lungo non sia per forza migliore è stato misurato. La prova
è quella di Liu e colleghi, la stessa da cui viene l'idea dei fogli sepolti in
mezzo alla pila; qui conta l'altra metà del risultato, quella che riguarda la
lunghezza. Al modello si davano una domanda e un mucchio di documenti in cui
cercare la risposta, e il documento giusto veniva messo ora in cima, ora in
mezzo, ora in fondo. Con venti o trenta documenti, e quello giusto nel mezzo,
il modello rispondeva peggio di quando non riceveva nessun documento e doveva
rispondere a memoria. Si trattava di un modello solo, e di quel momento: vale
il fatto che, oltre un certo punto, aggiungere documenti peggiora la risposta,
non il numero preciso a cui questo succede. Nemmeno una finestra più capiente
bastava: due dei modelli provati esistevano anche in una versione capace di
contenere molto più testo, che non sfruttava meglio i documenti ricevuti. [Lo
spazio dichiarato non è lo spazio che il modello sa sfruttare]{.pt-matita}.

`````

`````{tab} Superiore

I guasti di *distraction* e di *confusion* si possono leggere come una
diluizione dell'attenzione, secondo un'interpretazione che non viene dalla
letteratura: man mano che il contesto si allunga, l'attenzione si distribuisce
su più token, e la capacità del modello di isolare quelli rilevanti diminuisce.
I fenomeni si sovrappongono più di quanto la distinzione dei nomi lasci
pensare. Liu e colleghi {cite}`liu2024lost` misurano l'effetto della posizione,
cioè la curva a U dell'accuratezza in funzione del punto in cui si trova
l'informazione, e insieme quello della lunghezza. Sul QA multi-documento fanno
variare il numero di documenti in finestra. Su GPT-3.5-Turbo, nel caso peggiore
(quando il documento rilevante capita in mezzo), con venti o trenta documenti
l'accuratezza scende sotto quella a libro chiuso, cioè sotto il 56,1 per cento
di risposte esatte che quel modello ottiene senza alcun documento davanti. Il
numero riguarda un solo modello in un dato momento, e non va trattato come una
soglia universale; vale invece il fatto che la curva, a un certo punto, piega
verso il basso, e che da lì in poi aggiungere contesto fa più danno che
vantaggio.

Dallo stesso lavoro viene un secondo risultato: i modelli a contesto esteso,
almeno dove il confronto è possibile, non usano il loro contesto meglio dei
modelli da cui derivano, e quindi [la finestra dichiarata non è la
finestra utile]{.pt-matita}. Il benchmark RULER, nel 2024, misura lo stesso
scarto su diciassette modelli: tutti dichiarano una finestra di almeno 32.000
token, e a quella lunghezza solo la metà mantiene prestazioni soddisfacenti
{cite}`hsieh2024ruler`. La *distraction* del catalogo è quest'ultimo effetto
visto dal lato pratico, con soglie osservate a partire dalle decine di
migliaia di token, a seconda del modello; la *confusion* è invece il caso in
cui token irrilevanti, ma presenti, attirano indebitamente l'attenzione. Il
*poisoning* è di natura diversa, perché è un problema di veridicità dello
stato e non di posizione, e il *clash* è un problema di coerenza
dell'insieme.

A ogni guasto si può associare un rimedio: *compress* contro la *distraction*,
*select* contro la *confusion*, l'igiene dello stato (rimuovere ciò che si è
rivelato falso) contro il *poisoning*, la deduplicazione delle fonti contro il
*clash*. È un'associazione plausibile, ma non misurata. Contro il *poisoning*
il rimedio più semplice è anche il più drastico: azzerare la sessione e
ripartire da un contesto pulito, portando con sé solo ciò che è stato
verificato.

`````

## Scrivere il contesto una volta sola: il PRP

Montare bene un contesto richiede fatica, ma quella fatica si può fare una
volta sola: invece di ricostruire tutto da capo a ogni lavoro, si prepara in
anticipo un documento che contiene il necessario, e si consegna quello. L'idea
nasce per gli assistenti che scrivono codice, ma vale anche per chi usa solo
la chat, dove un documento di istruzioni preparato bene, incollato all'inizio
della conversazione, svolge la stessa funzione. Il nome è **PRP**, *Product
Requirement Prompt*, cioè il prompt che descrive in modo completo che cosa si
vuole ottenere. Lo ha proposto Rasmus Widing nel giugno 2025
{cite}`widing2025prp`, e lo ha reso noto poche settimane dopo il template di
progetto pubblicato da Cole Medin {cite}`medin2025contextintro`.

`````{tab} Elementare

A un falegname puoi dire «fammi un tavolo», oppure puoi consegnargli un
progetto completo: le misure, il tipo di legno, la foto di un tavolo che ti
piace, perché il tuo sia nello stesso stile, e le due pagine del catalogo della
ferramenta con le viti giuste, invece del catalogo intero. In fondo al foglio
c'è il dettaglio decisivo, la regola che stabilisce se il tavolo è riuscito:
«deve stare in piano e reggere 40 chili». Con il progetto in mano il falegname
lavora quasi da solo e sbaglia di meno, perché ha davanti tutto ciò che gli
serve *prima* di cominciare. La regola finale, poi, non serve solo a te, ma
anche a lui: quando il tavolo è pronto, [lui lo appoggia a terra, ci carica
sopra il peso e, se traballa, ripialla la gamba troppo lunga prima di
consegnartelo]{.pt-matita}. Il PRP è quel foglio, scritto per un assistente che
programma: le regole, gli esempi, le pagine di manuale che servono e la prova
finale, tutto insieme. Nel lavoro successivo cambia la richiesta, mentre le
regole e lo schema del foglio si riusano.

`````

`````{tab} Superiore

Un PRP tipico raccoglie quattro componenti. Il primo è il file delle regole
di progetto, versionato accanto al codice (`CLAUDE.md` o `AGENTS.md`,
a seconda dell'assistente), con le convenzioni, i vincoli e ciò che va
evitato; il {doc}`repository come memoria
</Harness/il-repository-come-memoria>` tratta questo file come un indice e non
come un manuale. Il secondo è una raccolta di esempi di codice tratti dal
repository, che condizionano l'assistente allo stile reale del progetto invece
che a uno stile generico. Il terzo è la documentazione pertinente (API,
riferimenti), cioè una selezione e non l'intera libreria. Il quarto è un
**validation gate**, cioè il criterio oggettivo con cui verificare che il
lavoro sia davvero finito: i test da far passare, il *linter*, il comando che
deve restituire zero. I primi tre componenti sono context engineering allo
stato puro, perché rendono esplicite le mosse *select* e *write* in un
artefatto versionabile. Il quarto anticipa la {doc}`sezione sul loop
engineering <loop-engineering>`: [il *validation gate* è il seme del loop
engineering]{.pt-matita}, perché trasforma un tentativo singolo in un ciclo, in
cui si genera, si verifica con il gate e, se la verifica fallisce, si ripete
con l'esito nel contesto. Che fornire al modello più contesto strutturato
riduca gli errori è un'affermazione di chi propone il metodo
{cite}`medin2025contextintro`: un'intuizione sensata, ma senza un confronto
controllato alle spalle.

`````

La stessa idea ha anche una variante più leggera. Invece del progetto per un
singolo lavoro, si inserisce nel contesto un metodo di lavoro: schemi di
ragionamento riusabili, come «scomponi il problema» o «verifica il risultato»,
che fanno da impalcatura al modo in cui il modello procede. Ebouky, Bartezzaghi
e Rigotti li hanno studiati con il nome di **strumenti cognitivi** (*cognitive
tools*), e hanno misurato che, con questi schemi nel contesto, il modello
risolve più problemi di matematica senza che i suoi pesi siano stati modificati
{cite}`ebouky2025cognitive`. È lo stesso principio del PRP, applicato al
ragionamento invece che al codice, e si colloca un gradino sopra gli «organi»
della scala di Kim, fra quelli che Kim chiama «sistemi neurali»: non un singolo
prompt, ma uno schema che mette in fila più passi.

Che la materia stia prendendo la forma di una disciplina lo mostra
un'indagine del 2025, che ha classificato oltre millequattrocento articoli
scientifici sul tema {cite}`mei2025context`. Da una parte stanno i componenti
di base: come il contesto si recupera o si genera, come lo si elabora, come lo
si gestisce e lo si comprime. Dall'altra stanno i sistemi che li mettono
insieme, cioè il RAG, le memorie, il ragionamento con gli strumenti e i
sistemi multi-agente. La finestra di contesto, in definitiva, va progettata
come un sistema, e non trattata come una casella di testo.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Al modello non arriva solo la tua frase, ma un carico intero, che il
  programma ricostruisce a ogni richiesta: le istruzioni generali, gli esempi,
  le parti di documento che servono e il riassunto degli scambi precedenti. Il
  context engineering consiste nel progettare quel carico, di cui la tua frase
  è soltanto l'ultima riga.
- Il contesto non è tutto uguale: ce n'è di semplice come un atomo (una regola
  sola) e di complesso come un corpo (più passi coordinati). Il gradino della
  scala dice dove intervenire: in basso si riscrive la frase, in alto si
  governa ciò che entra e ciò che esce a ogni passo. Le proposte in cima alla
  scala sono ancora idee di ricerca, non tecniche pronte.
- Montare il contesto è come fare la valigia con un limite di peso: prima
  l'indispensabile, poi il resto in ordine di priorità finché c'è spazio, e
  ciò che quasi ci sta lo porti a metà. Poiché il modello usa bene l'inizio e
  la fine del testo che legge e trascura il centro (*lost in the middle*
  {cite}`liu2024lost`), il pezzo più importante va messo a un estremo e mai
  nel mezzo: il montatore del contesto lo mette in fondo, subito prima della
  domanda, e il secondo apre il contesto.
- Con una scrivania piccola si compiono quattro azioni: scrivere fuori ciò che
  adesso non serve, selezionare ciò che serve e nient'altro, comprimere in
  poche righe una pila di appunti, isolare una parte del lavoro affidandola a
  un collega con la sua scrivania. Ognuna ha un costo, e i fogli che non
  cambiano stanno in cima, sempre nello stesso ordine, così non vanno riletti.
- Un documento più lungo del tavolo si riassume a pezzi: in fila, con una
  scheda riscritta pezzo dopo pezzo, che esce più ricca di dettagli; oppure ad
  albero, con le schede delle schede: questo secondo modo è più rapido e,
  secondo le misure, più coerente.
- Un contesto si guasta in quattro modi: un errore entra e da quel momento
  viene ripetuto come se fosse vero; il contesto diventa così lungo che il
  modello si concentra sul testo che ha davanti e dimentica ciò che sa;
  dettagli inutili portano la risposta fuori strada; parti diverse si
  contraddicono a vicenda. Più lungo non vuol dire migliore: nella prova di
  Liu e colleghi, con venti o trenta documenti in finestra e quello giusto nel
  mezzo, le risposte erano peggiori di quelle date senza alcun documento, e
  una finestra più capiente non è per questo usata meglio. Quando una
  conversazione comincia a sbagliare, si apre una conversazione nuova.
- Il contesto si può preparare una volta e riusare: è il PRP, un foglio di
  progetto che contiene le regole, gli esempi, le pagine di manuale che
  servono e, elemento decisivo, la prova che stabilisce se il lavoro è finito.
  Questa prova è il ponte verso il {doc}`loop engineering <loop-engineering>`.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il context engineering {cite}`karpathy2025context` sposta l'unità di lavoro
  dal singolo messaggio (il prompt) all’intero payload che riempie la finestra
  a ogni passo, cioè a un sistema di regole, esempi, documentazione e
  validazione, e non a una «frase magica».
- Una scala di complessità utile è la metafora biologica di Kim: atomi
  (istruzioni) → molecole (*few-shot*) → cellule (memoria) → organi (flussi a
  più passi, sotto-agenti, strumenti). Kim aggiunge due gradini: i
  sistemi neurali (strumenti cognitivi, con qualche misura) e i campi, che
  sono una frontiera speculativa e non un risultato consolidato.
- Montare il contesto è un problema di budget, cioè uno zaino, che diventa
  frazionario una volta ammesso il troncamento. Gli elementi obbligatori sono
  fissi, i passaggi entrano finché c'è spazio, e la disposizione è a V, con il
  più rilevante in fondo e il secondo in testa: la curva del *lost in the
  middle* {cite}`liu2024lost` è infatti a U (nelle misure del 2023, buona
  all'inizio e alla fine, scadente al centro). L'ordine usato è per rilevanza
  $r_i$; lo zaino frazionario richiederebbe invece la densità $r_i/c_i$,
  mentre lo 0/1 si risolve in modo ottimo in $O(nB)$. Nel budget vanno contati
  anche i marcatori che il montaggio aggiunge, e la rilevanza non è additiva
  quando i passaggi si ripetono: da qui l'MMR.
- Il contesto si governa con quattro mosse, secondo la divisione di LangChain
  (Anthropic ne usa un'altra): write (conservare fuori dalla finestra), select
  (andare a prendere solo ciò che serve al passo corrente, l'operazione che
  sta anche dietro ai sistemi che recuperano documenti prima di rispondere
  {cite}`lewis2020retrieval`), compress (riassumere o potare), isolate
  (partizionare fra sotto-agenti). Ognuna perde qualcosa; inoltre la cache dei
  prompt premia un prefisso stabile, con ciò che cambia in fondo.
- Un documento più lungo della finestra si riassume in fila ($\lceil L/(w-s)
  \rceil$ chiamate sequenziali) o ad albero (circa altrettante chiamate, con un
  cammino critico logaritmico); nel confronto su cento libri l'albero produce
  meno errori di coerenza, ma conserva meno dettagli
  {cite}`chang2024booookscore`.
- Il catalogo di Breunig {cite}`breunig2025contexts` distingue quattro guasti:
  *poisoning* (un errore che si sedimenta e si autoalimenta), *distraction* (il
  contesto lungo che fa prevalere ciò che vi si legge su ciò che il modello ha
  appreso), *confusion* (token irrilevanti usati perché presenti) e *clash*
  (contesto contraddittorio). Lo studio sul *lost in the middle*
  {cite}`liu2024lost` misura sia l'effetto della posizione (curva a U) sia
  quello della lunghezza. Su GPT-3.5-Turbo, con venti o trenta documenti e nel
  caso peggiore (documento rilevante in mezzo), l'accuratezza scende sotto il
  risultato a libro chiuso, e la finestra dichiarata non è la finestra utile,
  come conferma anche RULER {cite}`hsieh2024ruler`. Contro il *poisoning* il
  rimedio più semplice è azzerare la sessione.
- Il PRP (Widing, 2025 {cite}`widing2025prp`) trasforma il context engineering
  in una procedura ripetibile, fatta di regole, esempi, documentazione e
  validation gate (il criterio oggettivo che stabilisce se il lavoro è
  finito). Il validation gate anticipa il {doc}`loop engineering
  <loop-engineering>`, in cui si verifica l'esito e si ripete il tentativo.
- Il costo della finestra e la memoria di un agente sono trattati nella
  {doc}`sezione sul contesto come interfaccia </Agenti/context-engineering>`;
  le forme di memoria descritte lì si rileggono come write, select, compress e
  isolate, mentre la posizione nella finestra resta una scelta a parte.
```

`````
