---
titolo_ricerca: "Verificatori: chi controlla la risposta di un modello"
descrizione: "Perché controllare una risposta costa meno che trovarla, il
  verificatore sul risultato e quello sui passaggi, il voto pesato, le
  etichette di processo ottenute senza persone e l’errore del verificatore,
  che si paga cercando troppo."
---
# I verificatori: chi controlla la risposta

Una griglia di sudoku compilata da qualcun altro si controlla in pochi secondi:
si scorrono le nove righe, le nove colonne e i nove riquadri, e in ciascuno
devono comparire le cifre da 1 a 9, una volta sola. Compilare la stessa griglia
partendo dalle poche cifre date può richiedere un’ora, e a volte ci si pianta.
Trovare una soluzione e riconoscerla quando c’è sono due lavori di peso diverso,
e il secondo è spesso il più leggero. Il calcolo che un modello spende mentre
risponde, oltre a quello speso per addestrarlo, rende di più proprio dove
qualcuno, o qualcosa, sa fare il secondo lavoro.

Questa asimmetria è già comparsa due volte. Nel
{doc}`post-training </Transformers/post-training>` una persona giudica due
poesie senza saperne scrivere una, e su questo si regge il modello di
ricompensa; dal {doc}`cancello di verifica </IngegneriaLLM/loop-engineering>`
del ciclo di un agente passa soltanto il codice a cui i test danno il via
libera. L’oggetto che controlla si chiama **verificatore**: una funzione $v(x,
y)$ che riceve un problema $x$ e una risposta $y$, oppure l’inizio di una
risposta, e restituisce un punteggio, tanto più alto quanto più la risposta
sembra corretta. Può essere un programma, come il confronto con un risultato
noto o una batteria di test, oppure un modello addestrato, e in quel caso vale
quanto ha imparato a distinguere il giusto dallo sbagliato. Nemmeno il
programma è infallibile: la risposta va prima estratta dal testo e portata in
una forma canonica, due passaggi che possono sbagliare (lo mostra la sezione
sul {doc}`rinforzo con ricompense verificabili <rinforzo-verificabile>`), e i
test controllano soltanto i casi che contengono. Rispetto al modello di
ricompensa dell’RLHF cambia ciò che si misura: lì il gradimento di una persona,
qui la correttezza.

Un verificatore può scegliere fra più risposte già scritte, guidare una ricerca
passo dopo passo o fare da ricompensa durante l’addestramento. La scelta fra
risposte già scritte viene per prima; la ricerca e la ricompensa hanno ciascuna
la sua sezione, {doc}`spendere il calcolo <spendere-il-calcolo>` e
{doc}`il rinforzo con ricompense verificabili <rinforzo-verificabile>`.

## Controllare costa meno che trovare

Perché un verificatore valga qualcosa, controllare una risposta deve costare
meno che produrla. Per il sudoku la differenza si può contare.

`````{tab} Elementare

Per controllare una griglia compilata basta una penna: spunti le cifre da 1 a 9
su ogni riga, poi su ogni colonna, poi in ciascuno dei nove riquadri. Sono
ventisette gruppi da nove caselle, 243 caselle da guardare in tutto, e alla
prima cifra ripetuta ti fermi: griglia sbagliata. Non ti serve sapere chi l’ha
compilata né come ha fatto, e nemmeno saper risolvere un sudoku.

Riempire la griglia è un altro mestiere. Parti da una ventina di cifre date,
provi un 1 in una casella vuota, e se non contraddice niente passi alla
successiva. Dopo dieci caselle ti accorgi che nessuna cifra va più bene: torni
indietro, cancelli, ripieghi su un’altra cifra, e ricominci da lì. Quante
caselle dovrai guardare non lo sai finché non finisci, e per le griglie cattive
sono moltissime. Contate da un programma che prova le cifre in ordine, su una
griglia difficile con sessanta caselle vuote, le due fatiche stanno nel
rapporto di circa quindicimila a uno.
[Chi controlla non ripercorre la strada di chi ha cercato, e per questo spende
tanto meno]{.pt-matita}.

Il sudoku è un caso comodo: le regole sono scritte e il controllo non sbaglia
mai, perché una griglia che lo supera è giusta.

`````

`````{tab} Superiore

Sia $R(x, y)$ la relazione che vale quando $y$ risolve $x$. Un verificatore
esatto è un programma che calcola $R$. Quando $R$ si calcola in tempo
polinomiale nella lunghezza di $(x, y)$, e $y$ ha lunghezza polinomiale in
quella di $x$, decidere se $x$ ha soluzione è un problema della classe NP: la
definizione riguarda il costo del controllo, non quello della ricerca. Che
trovare sia in generale più costoso che controllare è la questione aperta P
contro NP; qui interessa che per molti problemi, il sudoku generalizzato fra
questi, gli algoritmi di ricerca noti esplorano nel caso peggiore uno spazio
esponenziale, lontanissimo dal costo del controllo.

Per il sudoku $n^2 \times n^2$ (quello usuale ha $n = 3$) il controllo è la
congiunzione di $3n^2$ vincoli locali, ciascuno su $n^2$ caselle, e costa
$3n^4$ letture: 243 per $n = 3$, e meno ancora quando rifiuta, perché si ferma
al primo vincolo violato e accetta soltanto dopo averli verificati tutti. Con
$m$ caselle vuote, lo spazio delle griglie da riempire ha $(n^2)^m$ elementi,
cioè $9^{60}$ per la griglia del programma. Il ritorno indietro lo pota
drasticamente, ma il numero di letture resta di ordini di grandezza sopra
quello del controllo. Il verificatore, inoltre, riceve soltanto $(x, y)$: non
dipende da chi ha prodotto $y$, né dal modo in cui l’ha ottenuto, e per questo
si può applicare a qualunque generatore di risposte.

`````

Il programma del sudoku mette i due lavori sullo stesso piano, contando le
caselle che ciascuno legge. Il verificatore scorre i ventisette gruppi, il
risolutore prova una cifra per casella e torna indietro quando sbatte.

```python
# Controllare una griglia di sudoku e riempirla: quante caselle legge ciascuno dei due lavori.
PROBLEMA = ("800000000003600000070090200"
            "050007000000045700000100030"
            "001000068008500010090000400")      # 0 = casella vuota

righe = [[9 * r + c for c in range(9)] for r in range(9)]
colonne = [[9 * r + c for r in range(9)] for c in range(9)]
riquadri = [[9 * (3 * br + r) + 3 * bc + c for r in range(3) for c in range(3)]
            for br in range(3) for bc in range(3)]
GRUPPI = righe + colonne + riquadri             # i 27 gruppi che devono contenere 1..9


def controlla(griglia):
    """Verificatore: scorre i gruppi e si ferma al primo che non contiene 1..9."""
    lette = 0
    for g in GRUPPI:
        lette += 9
        if sorted(griglia[i] for i in g) != list(range(1, 10)):
            return False, lette
    return True, lette


def riempi(griglia):
    """Risolutore: prova una cifra per casella e torna indietro se sbatte."""
    lette = 0

    def libera(i, v):
        nonlocal lette
        for g in GRUPPI:
            if i in g:
                for j in g:
                    if j != i:
                        lette += 1
                        if griglia[j] == v:
                            return False
        return True

    def vai(i):
        while i < 81 and griglia[i] != 0:
            i += 1
        if i == 81:
            return True
        for v in range(1, 10):
            if libera(i, v):
                griglia[i] = v
                if vai(i + 1):
                    return True
                griglia[i] = 0
        return False

    return vai(0), lette


g = [int(c) for c in PROBLEMA]
vuote = g.count(0)
print(f"caselle vuote: {vuote}, griglie possibili ignorando le regole: 9^{vuote} = {9 ** vuote:.1e}")
trovata, lette_ricerca = riempi(g)
print(f"il risolutore ha trovato una soluzione: {trovata}, caselle lette: {lette_ricerca}")
accettata, lette_controllo = controlla(g)
print(f"il verificatore la accetta: {accettata}, caselle lette: {lette_controllo}")
print(f"rapporto fra i due lavori: {lette_ricerca / lette_controllo:.0f} a 1")
g[0], g[1] = g[1], g[0]                          # si scambiano due caselle
accettata, lette_controllo = controlla(g)
print(f"dopo lo scambio di due caselle la accetta: {accettata}, caselle lette: {lette_controllo}")
```

```text
caselle vuote: 60, griglie possibili ignorando le regole: 9^60 = 1.8e+57
il risolutore ha trovato una soluzione: True, caselle lette: 3674323
il verificatore la accetta: True, caselle lette: 243
rapporto fra i due lavori: 15121 a 1
dopo lo scambio di due caselle la accetta: False, caselle lette: 90
```

Per un modello di linguaggio l’asimmetria ha anche una forma di tempo. Scrivere
una soluzione di $T$ token richiede $T$ passi in successione, uno per token;
valutare una soluzione già scritta richiede di leggerla una volta sola, con
tutti i token sotto gli occhi e in parallelo. A parità di modello le operazioni
sono dello stesso ordine, ma la lettura non deve aspettare un token dopo
l’altro, e Lightman e colleghi ottengono i punteggi di tutti i passaggi di una
soluzione con una sola esecuzione in avanti della rete del verificatore
{cite}`lightman2023verify`. Cobbe e colleghi attribuiscono il vantaggio dei
verificatori a due cause: la possibilità di scegliere fra molte risposte, e il
fatto che verificare è in generale un compito più semplice di generare
{cite}`cobbe2021training`. Nei loro esperimenti un modello grande che scrive,
affiancato da un verificatore piccolo, se la cava meglio del caso opposto, e
gli autori ne danno una lettura prudente, secondo cui il verificatore piccolo
si appoggia probabilmente a indizi grossolani per separare le soluzioni, più
che a un controllo accurato.

Il verificatore esatto del sudoku è un caso fortunato, e quasi sempre la
situazione è un’altra. Controllare non costa meno quando manca una risposta di
riferimento: se l’unico modo di sapere se un risultato è giusto è rifare il
calcolo, il verificatore ripete il lavoro del risolutore. Senza un risultato
facile da controllare, osservano Lightman e colleghi a proposito di chi
etichetta i passaggi di un ragionamento, stabilire che una soluzione è corretta
equivale a cercarne il primo errore {cite}`lightman2023verify`: il controllo
resta possibile, ma diventa una lettura di tutta la strada, passaggio per
passaggio. Non costa meno nemmeno quando la qualità è un giudizio e non un
fatto, come per una poesia o per un riassunto: lì il verificatore è un modello
che ha imparato a prevedere un giudizio, e può sbagliare. E può controllare
meno di quanto si crede, perché il {doc}`cancello dei
test </IngegneriaLLM/loop-engineering>` dice con certezza che un codice
bocciato è sbagliato, ma non che un codice promosso sia giusto.

## Scegliere fra N risposte: best-of-N e voto pesato

Il modo più semplice di usare un verificatore ha tre passi. Si fanno scrivere al
modello $N$ risposte indipendenti allo stesso problema, il verificatore dà un
punteggio a ciascuna, e si tiene quella che ha il punteggio più alto. Si chiama
**best-of-N**, e con un verificatore esatto dà lo stesso esito del pass@$N$
incontrato nella {doc}`sezione sul calcolo speso mentre si risponde
</Transformers/post-training>`: il problema è risolto se almeno una delle $N$
risposte è giusta. Il voto di maggioranza della
{doc}`self-consistency </IngegneriaLLM/prompt-engineering>` è la variante senza
verificatore, in cui ogni risposta pesa uguale. Il **voto pesato** sta in mezzo:
ogni risposta vota, e il suo voto vale quanto il punteggio che il verificatore
le assegna.

`````{tab} Elementare

Marta compra tre quaderni da 2,40 euro e due penne da 1,15 euro, e paga con un
biglietto da 10. Il conto giusto è 7,20 per i quaderni più 2,30 per le penne,
cioè 9,50, e il resto è di 0,50 euro. Dai lo stesso problema a otto amici. Tre
arrivano a 0,50. Quattro si dimenticano le penne e scrivono 2,80. Uno ne conta
una sola e scrive 1,65.

Se conti i fogli per risposta, vince 2,80 con quattro voti contro tre, e la
maggioranza sbaglia, perché quattro amici sono inciampati nella stessa svista.
Una nona persona, che non ha risolto niente, guarda i fogli e a ciascuno dà un
voto da 0 a 1 a seconda di quanto il ragionamento le sembra corretto: 0,9, 0,8
e 0,9 ai tre giusti, 0,3, 0,2, 0,4 e 0,1 a quelli senza penne, 0,2 all’ultimo.
Con questi voti puoi scegliere in due modi. Puoi tenere il foglio col voto più
alto, e ti ritrovi con uno che dice 0,50. Oppure puoi far contare tutti i
fogli, ciascuno con un peso uguale al proprio voto: i tre giusti pesano 2,6 in
tutto, i quattro senza penne 1,0, e vince ancora 0,50. Fra i due estremi c’è
una scala. Se ogni decimo di voto in più raddoppia il peso, un foglio da 0,9
pesa sessantaquattro volte uno da 0,3, e il foglio migliore decide quasi da
solo: più il peso cresce in fretta con il voto, più ci si avvicina a «tieni il
più alto»; se tutti pesano uguale, si torna a contare i fogli. Contare ha senso
perché la risposta è un numero, e fogli diversi possono arrivare allo stesso:
se agli amici avessi chiesto un tema, ogni foglio direbbe una cosa sua, contati
pareggerebbero tutti a uno, e pesandoli vincerebbe il foglio col voto più alto.

I due modi si separano quando chi controlla viene ingannato. Se il foglio senza
penne che aveva preso 0,3 ha un’aria così curata da meritarsi 0,95, il primo
modo lo sceglie e la risposta è sbagliata; nel secondo i quattro fogli senza
penne pesano 1,65, meno dei 2,6 dei tre giusti, e la risposta regge. [Tenere il
voto più alto affida tutto a un solo giudizio, mentre sommare i voti lo
diluisce fra tutti i fogli]{.pt-matita}.

`````

`````{tab} Superiore

Si campionano $N$ risposte indipendenti $y_1, \dots, y_N$ dal modello,
cioè da $\pi_\theta(\cdot \mid x)$, con risposte finali $a_1, \dots, a_N$, e si
calcolano i punteggi $v_i = v(x, y_i) \in [0, 1]$. Il best-of-N tiene la
risposta di punteggio massimo, $y_{i^\star}$ con
$i^\star = \arg\max_i v_i$. Il voto di maggioranza è
$\hat{a} = \arg\max_a \sum_i \mathbb{1}[a_i = a]$, e il voto pesato di Li e
colleghi lo generalizza dando a ogni risposta il peso del suo punteggio,

$$
\hat{a} = \arg\max_a \sum_{i=1}^{N} \mathbb{1}[a_i = a]\; v_i ,
$$

dove $\mathbb{1}[\cdot]$ vale 1 se la condizione è vera e 0 altrimenti
{cite}`li2023stepaware,wang2024mathshepherd`. In generale il peso è una funzione
crescente $\varphi(v_i)$: con $\varphi \equiv 1$ si ottiene la maggioranza; con
$\varphi(v) = e^{\tau v}$ e $\tau \to \infty$ la somma è dominata dal termine
più grande e si ottiene il best-of-N, se i punteggi sono distinti. I lavori
citati usano il peso lineare $\varphi(v) = v$, che sta in mezzo; la famiglia
esponenziale serve a vedere le tre regole come lo stesso voto con pesi
diversi. Con $\tau$ si sceglie quanto fidarsi del verificatore: il best-of-N
dipende dal solo punteggio massimo, il voto pesato dalla somma di tutti.

Le tre regole, però, non chiedono la stessa cosa alle risposte. Il best-of-N
confronta soltanto i punteggi, mentre la maggioranza e il voto pesato
raggruppano le risposte con $\mathbb{1}[a_i = a]$, e presuppongono che le
risposte finali cadano in un insieme fisso, come i numeri, dove soluzioni
diverse arrivano allo stesso $a$ {cite}`wang2023selfconsistency`. Programmi e
dimostrazioni, come testi, non coincidono quasi mai: con $N$ gruppi di un solo
elemento ogni $\varphi$ crescente restituisce il best-of-N, e la maggioranza un
pareggio fra tutte le risposte, a meno di definire quando due risposte dicono
la stessa cosa.

`````

Il programma applica le tre regole a otto risposte allo stesso problema: tre
quaderni da 2,40 euro e due penne da 1,15, pagati con un biglietto da 10, con
resto giusto 0,50. Tre risposte sono giuste, quattro dimenticano le penne e una
ne conta una sola; il verificatore le giudica prima con attenzione, poi
lasciandosi ingannare da una risposta sbagliata a cui dà 0,95.

```python
# Marta compra 3 quaderni da 2,40 e 2 penne da 1,15 e paga con 10 euro: il resto e' 0,50.
resto_giusto = 10 - (3 * 2.40 + 2 * 1.15)
print(f"resto giusto: {resto_giusto:.2f}")

# Otto fogli: (risposta finale, punteggio dato dal verificatore).
fogli = [("0,50", 0.9), ("0,50", 0.8), ("0,50", 0.9),                # tre giusti
         ("2,80", 0.3), ("2,80", 0.2), ("2,80", 0.4), ("2,80", 0.1),  # quattro dimenticano le penne
         ("1,65", 0.2)]                                              # uno ne conta una sola


def voto(fogli, peso):
    """Somma per ogni risposta il peso dei fogli che la danno; vince la somma maggiore."""
    somme = {}
    for risposta, v in fogli:
        somme[risposta] = somme.get(risposta, 0.0) + peso(v)
    return max(somme, key=somme.get), {r: round(s, 2) for r, s in somme.items()}


def migliore(fogli):
    return max(fogli, key=lambda f: f[1])[0]


def esamina(titolo, fogli):
    print(titolo)
    print("  maggioranza :", voto(fogli, lambda v: 1.0))
    print("  voto pesato :", voto(fogli, lambda v: v))
    print("  best-of-N   :", migliore(fogli))


esamina("verificatore attento", fogli)
ingannato = list(fogli)
ingannato[3] = ("2,80", 0.95)                    # un foglio sbagliato ha un'aria curatissima
esamina("verificatore ingannato da un foglio", ingannato)
```

```text
resto giusto: 0.50
verificatore attento
  maggioranza : ('2,80', {'0,50': 3.0, '2,80': 4.0, '1,65': 1.0})
  voto pesato : ('0,50', {'0,50': 2.6, '2,80': 1.0, '1,65': 0.2})
  best-of-N   : 0,50
verificatore ingannato da un foglio
  maggioranza : ('2,80', {'0,50': 3.0, '2,80': 4.0, '1,65': 1.0})
  voto pesato : ('0,50', {'0,50': 2.6, '2,80': 1.65, '1,65': 0.2})
  best-of-N   : 2,80
```

La maggioranza sbaglia in tutti e due i casi, perché la svista è condivisa. Il
best-of-N sbaglia solo quando il verificatore viene ingannato, mentre il voto
pesato regge perché il peso delle risposte sbagliate si somma e non basta a
coprire quello delle giuste.

Con problemi veri la procedura è la stessa. Cobbe e colleghi la applicano ai
problemi di aritmetica di GSM8K: per ogni problema di addestramento il
generatore scrive cento soluzioni, ciascuna etichettata giusta o sbagliata dal
solo risultato finale, e il verificatore impara a prevedere quell’etichetta. In
prova il modello scrive cento soluzioni, il verificatore le ordina e se ne tiene
una {cite}`cobbe2021training`. Se invece di una sola si fanno votare le prime
della classifica, il numero giusto di votanti cresce con il numero di
soluzioni. Con cento soluzioni conviene far votare le prime tre-cinque, con 3200
circa le prime trenta.

Il verificatore più economico è il modello stesso, con la probabilità che
assegna alla propria soluzione, presa come esponenziale della media delle
log-probabilità dei token perché le soluzioni lunghe non partano svantaggiate.
Gli autori della self-consistency la usano come peso nel voto e, su GSM8K con
un modello da 540 miliardi di parametri, ottengono il 74,1%, contro il 74,4%
della maggioranza; con la probabilità dell’intera soluzione, senza la media, il
voto scende al 59,9%. Le soluzioni campionate sembrano al modello quasi
ugualmente probabili, e gli autori ne concludono che il modello non è ben
calibrato e distingue male le soluzioni giuste dalle sbagliate
{cite}`wang2023selfconsistency`.

## Giudicare il risultato o giudicare i passaggi

Il verificatore di Cobbe impara da una sola informazione, cioè se il risultato
finale è giusto. Nella versione migliore dà un punteggio dopo ogni token, ma
sempre con quell’unica etichetta. È un **verificatore sul risultato** (in
inglese *outcome reward model*, ORM). Lo stesso addestramento si può condurre
un passaggio alla volta: un **verificatore sui passaggi** (*process reward
model*, PRM) dà un punteggio a ciascun passo del ragionamento, e non soltanto
alla soluzione intera. La distinzione fra supervisione sul risultato e
supervisione sul processo è descritta da Uesato e colleghi
{cite}`uesato2022solving`. Una soluzione si scrive come sequenza di passaggi
$y = (u_1, \dots, u_L)$, e $u_{\le k}$ indica i suoi primi $k$ passaggi. Il
verificatore sul risultato calcola $v(x, y)$, quello sui passaggi calcola
$v(x, u_{\le k})$ per ogni $k$, cioè il punteggio del passaggio $u_k$ dopo aver
letto i primi $k$.

`````{tab} Elementare

Una contabile somma le spese di un mese: sei righe, e in fondo un totale. Chi
controlla il registro può guardare soltanto il totale e confrontarlo con quello
atteso, oppure rifare le righe una a una con gli scontrini in mano. Il primo
controllo costa un istante, e ha un punto cieco: se una riga è sbagliata di 40
euro in più e un’altra di 40 in meno, i due errori si compensano, il totale
quadra e il registro passa con due righe sbagliate. Fra i registri che quadrano,
quelli che nascondono almeno una riga sbagliata sono una quota piccola ma non
nulla. In una simulazione di registri da sei righe, ciascuna giusta nel 90% dei
casi, e con un totale che dopo un errore quadra per caso una volta su venti,
sono il 4,2%. Questa quota si chiama tasso di errore di traccia (la traccia è
la strada scritta, riga per riga), e un buon metodo la porta più in basso che
può.

Chi rifà le righe scopre dove ci si è sbagliati, e dà un voto a ciascuna. Si
ferma alla prima riga sbagliata: sapere dov’è basta a dire che il registro non
va, e controllare le righe dopo non cambierebbe il verdetto. Per giudicare tutto
il registro con un numero solo ci sono due strade. Si moltiplicano i voti delle
righe, perché il registro è buono soltanto se lo sono tutte: tre righe da 0,95
valgono 0,857, e dodici righe da 0,95 valgono 0,540, quindi un registro lungo è
più difficile da promuovere anche quando ogni riga è buona quanto quelle del
registro corto. Oppure ci si affida alla riga peggiore, e la lunghezza non
conta. Né il totale atteso né gli scontrini, però, accompagnano un registro
nuovo, e i verdetti dati sui registri d’esercizio servono a insegnare a un
controllore a indovinarli da solo, sul totale nel primo caso, riga per riga nel
secondo. [Il controllo riga per riga vede gli errori che il totale nasconde, ma
costa uno scontrino e una persona capace di leggerlo per ogni riga]{.pt-matita}.

`````

`````{tab} Superiore

Sia $a^\star$ la risposta di riferimento del problema e $a$ la risposta finale
estratta da $y$. Il verificatore sul risultato, di parametri $\omega$, si
addestra con l’entropia incrociata binaria sull’etichetta
$\mathbb{1}[a = a^\star]$,

$$
\mathcal{L}_{\text{ORM}}(\omega) = -\,\mathbb{E}\Big[\mathbb{1}[a = a^\star]\log v_\omega(x, y)
+ \big(1 - \mathbb{1}[a = a^\star]\big)\log\big(1 - v_\omega(x, y)\big)\Big].
$$

L’etichetta si ottiene senza persone, ma è imperfetta: una soluzione che
raggiunge il risultato giusto per una strada sbagliata riceve etichetta 1. Il
verificatore sui passaggi applica la stessa perdita a ogni passaggio, con
etichetta $c_k \in \{0, 1\}$ (1 se $u_k$ è corretto) e punteggio
$v_k = v_\omega(x, u_{\le k})$,

$$
\mathcal{L}_{\text{PRM}}(\omega) = -\,\mathbb{E}\Big[\sum_{k=1}^{K}\big(c_k \log v_k
+ (1 - c_k)\log(1 - v_k)\big)\Big],
$$

dove $K$ è l’indice del primo passaggio sbagliato, o $L$ se sono tutti
corretti. Fermandosi lì, osservano Lightman e colleghi, le due supervisioni
rivelano entrambe che c’è un errore e la seconda aggiunge soltanto dove, e
l’etichettatura costa a una persona quanto trovare il primo errore
{cite}`lightman2023verify`. Le loro etichette hanno in realtà tre classi
(positiva, negativa e neutra, per i passaggi ambigui), e i neutri contano come
corretti. Per confrontare soluzioni serve un solo numero. Gli stessi autori
usano il prodotto $\prod_{k=1}^{L} v_k$, che è la probabilità che tutti i
passaggi siano corretti se ciascun $v_k$ è la probabilità, calibrata, che il
passaggio $k$ sia corretto dato che lo sono i precedenti, cioè proprio ciò che
stima un addestramento fermato al primo errore; l’alternativa è il minimo
$\min_k v_k$. Nella scelta fra soluzioni le due regole differiscono di poco
(78,2% contro 77,6% nel loro confronto), mentre il prodotto penalizza un poco
le soluzioni più lunghe.

Il vantaggio da misurare è quello sui passaggi stessi. Uesato e colleghi lo
definiscono come tasso di errore di traccia: la frazione dei problemi con
risposta finale giusta in cui almeno un passaggio è sbagliato secondo chi
annota, e più è bassa meglio è {cite}`uesato2022solving`.

`````

La simulazione genera centomila soluzioni a sei passaggi e conta i casi in cui
il risultato è giusto per una strada sbagliata; poi confronta prodotto e minimo
su una soluzione corta e su una lunga.

```python
import random

random.seed(7)
L = 6               # passaggi di una soluzione
PASSO_OK = 0.9      # probabilita' che un passaggio riesca, se i precedenti sono giusti
PER_CASO = 0.05     # dopo un errore non si recupera, ma il totale puo' tornare per caso


def risolvi():
    """Una soluzione: (primo passaggio sbagliato, 0 se nessuno; totale giusto o no)."""
    for k in range(1, L + 1):
        if random.random() > PASSO_OK:
            return k, random.random() < PER_CASO
    return 0, True


prove = [risolvi() for _ in range(100_000)]
totale_giusto = [k for k, ok in prove if ok]
per_caso = sum(1 for k in totale_giusto if k > 0)
print(f"soluzioni con il totale giusto: {len(totale_giusto)}")
print(f"  di cui con almeno un passaggio sbagliato: {per_caso} ({per_caso / len(totale_giusto):.1%})")

# Un solo punteggio per soluzione, a partire da quelli dei passaggi: prodotto oppure minimo.
for n_passaggi in (3, 12):
    punteggi = [0.95] * n_passaggi
    prodotto = 1.0
    for v in punteggi:
        prodotto *= v
    print(f"{n_passaggi:2d} passaggi da 0,95 ciascuno: prodotto {prodotto:.3f}, minimo {min(punteggi):.2f}")
```

```text
soluzioni con il totale giusto: 55530
  di cui con almeno un passaggio sbagliato: 2354 (4.2%)
 3 passaggi da 0,95 ciascuno: prodotto 0.857, minimo 0.95
12 passaggi da 0,95 ciascuno: prodotto 0.540, minimo 0.95
```

Nella simulazione i parametri sono scelti a mano (il 90% di riuscita per
passaggio, il 5% di totali che tornano per caso), e la quota del 4,2% mostra il
meccanismo e non misura un modello vero. Le misure vere vengono da due lavori.
Uesato e colleghi, su GSM8K, trovano che la supervisione sul risultato e quella
sul processo portano a tassi simili di risposta finale sbagliata, e che la
differenza sta nei passaggi. Fra i modelli addestrati con il rinforzo
direttamente contro la correttezza del risultato il miglior tasso di errore di
traccia è del 12,4%, contro il 3,8% del miglior metodo con supervisione di
processo. Sono stime rumorose, perché a seconda che servano tutti e due i
valutatori a segnare l’errore o ne basti uno, la prima va dal 2,1 al 22,8% e la
seconda dallo 0,5 al 7,1%. Gli stessi autori trovano anche che un verificatore
sul risultato appreso finisce per imitare il giudizio sui passaggi, e il
rinforzo contro un verificatore di questo tipo, invece che contro la sola
correttezza del risultato, porta l’errore di traccia al 5,5%
{cite}`uesato2022solving`. Lightman e colleghi ripetono il confronto su
problemi più difficili, quelli di MATH {cite}`hendrycks2021math`, con un
modello più capace e molta più supervisione. Scegliendo la migliore fra 1860
soluzioni per problema, su 500 problemi di prova, il verificatore sui passaggi
risolve il 78,2% dei problemi, quello sul risultato il 72,4% e il voto di
maggioranza il 69,6%, e il distacco cresce con $N$ {cite}`lightman2023verify`.
I due insiemi di addestramento non sono alla pari: il verificatore sul
risultato ha visto un ordine di grandezza di soluzioni in più, quello sui
passaggi 800 000 etichette scritte da persone su 75 000 soluzioni a 12 000
problemi. Gli autori ripetono per questo il confronto su scala ridotta, dove
l’unica differenza è il tipo di supervisione, e il verificatore sui passaggi
resta in vantaggio.

## Le etichette dei passaggi senza persone

Le etichette di passaggio di Lightman le hanno scritte persone, e il lavoro
costa. Wang e colleghi ottengono etichette dello stesso tipo senza persone, a
partire dal solo risultato di riferimento {cite}`wang2024mathshepherd`. Per
giudicare un passaggio ripartono da lì: un modello, il completatore, scrive più
continuazioni, i **completamenti**, e si guarda quanti arrivano alla risposta
di riferimento. Il passaggio riceve 1 se almeno uno ci arriva (la stima
*hard*), oppure la quota di quelli che ci arrivano (la stima *soft*). Il gesto
è quello del {doc}`metodo Monte Carlo </ReinforcementLearning/monte-carlo>`,
che stima il valore di una posizione giocando partite da lì in avanti, e i
completamenti sono i *rollout* della {doc}`ricerca ad
albero </DeepReinforcementLearning/mcts-alphago>`. Il valore di un passaggio è
dunque la sua possibilità di arrivare al risultato giusto, la stessa idea di
valore delle {doc}`funzioni valore </ReinforcementLearning/mdp-valore>`.

`````{tab} Elementare

Rifare le righe del registro con gli scontrini è lento, e c’è una scorciatoia
quando si conosce il totale giusto, quello che il registro avrebbe dovuto dare.
Si prende la riga da giudicare e da lì si fa ripartire il calcolo a otto
contabili diversi, ciascuno col suo modo di proseguire. Se da quella riga in poi
quasi tutti arrivano al totale giusto, la riga è buona; se quasi nessuno ci
arriva, la riga ha messo il registro su una strada che non porta lì. Il voto
della riga è la quota di contabili che arrivano al totale giusto, e per averlo
basta contare. A farlo per tutte le righe di tutti i registri servono sei
ripartenze per otto contabili, quarantotto per ogni registro.

Il voto non dice che la riga è giusta: dice che da lì si può ancora arrivare al
totale. Una riga giusta in un registro lungo e difficile prende un voto
mediocre, perché i contabili che proseguono possono sbagliare più avanti; una
riga sbagliata non prende zero, perché un contabile può arrivare al totale
giusto per puro caso. Si può contare in due modi. Con il primo, la stima hard,
la riga si salva se almeno un contabile arriva al totale, e basta un contabile
fortunato a salvare una riga sbagliata. Con il secondo, la stima soft, il voto
è la quota di chi ci arriva, e un contabile fortunato pesa un ottavo. Nella
pratica i controllori addestrati con l’una o con l’altra conta vengono quasi
uguali, e si usa volentieri la prima, che è più semplice. Anche qui il totale
giusto esiste soltanto per i registri d’esercizio. [I voti raccolti sugli
esercizi servono a insegnare a un controllore a darli da solo, su righe che non
ha mai visto, senza far ripartire nessuno]{.pt-matita}.

`````

`````{tab} Superiore

Dato un prefisso $(x, u_{\le k})$, il completatore genera $M$ completamenti
indipendenti, che terminano con le risposte finali $a_1, \dots, a_M$. Con
$a^\star$ la risposta di riferimento, Wang e colleghi definiscono due stimatori
dell’etichetta del passaggio $k$, quello *hard* e quello *soft*:

$$
\hat{c}_k^{\text{hard}} = \mathbb{1}\big[\exists\, j : a_j = a^\star\big],
\qquad
\hat{c}_k^{\text{soft}} = \frac{1}{M}\sum_{j=1}^{M} \mathbb{1}[a_j = a^\star].
$$

Lo stimatore soft è una stima Monte Carlo del valore del prefisso rispetto al
completatore, $V(x, u_{\le k}) = \Pr[a = a^\star \mid x, u_{\le k}]$, cioè la
funzione valore di un processo che dà ricompensa 1 se la risposta finale è
giusta e 0 altrimenti, senza sconto. L’etichetta che ne risulta misura il
potenziale di un passaggio e non la sua correttezza: un passaggio corretto di
un problema difficile ha $V < 1$, e il completatore può arrivare a $a^\star$
anche dopo un passaggio sbagliato. Lo stimatore hard è distorto verso l’alto:
se $V(x, u_{\le k})$ è il valore vero, vale 1 con probabilità $1 - (1 - V)^M$,
che per $V = 0{,}05$ e $M = 8$ supera un terzo. Wang e colleghi addestrano
comunque il loro PRM con lo stimatore hard, con $M = 8$ completamenti scritti
da LLemma-7B, perché si inserisce senza modifiche nell’addestramento di un
modello di linguaggio; i verificatori addestrati con l’uno o con l’altro
stimatore non mostrano differenze sostanziali, e su 160 passaggi annotati a
mano le etichette hard date con LLaMA2-70B come completatore concordano con
quelle umane nell’86% dei casi già con $M = 4$. Etichettare una soluzione di
$L$ passaggi richiede $M L$ completamenti, che scrivono in tutto $M L (L -
1)/2$ passaggi nuovi (quelli che partono dall’ultimo passaggio non ne scrivono,
perché resta da dare soltanto la risposta). Con le etichette si addestra il PRM
con la stessa perdita binaria del verificatore sui passaggi, e il completatore
serve solo in addestramento: la risposta di riferimento è nota soltanto per i
problemi di esercizio, mentre in uso il verificatore sui passaggi dà i punteggi
da solo.

Nel modello giocattolo della simulazione, con $\rho = 0{,}9$ la probabilità che
un passaggio riesca (indipendente dagli altri) e $\zeta = 0{,}05$ quella che il
totale torni per caso dopo un errore (`PASSO_OK` e `PER_CASO` nel codice), un
prefisso di $k$ passaggi giusti ha valore
$V_k = \rho^{L-k} + (1 - \rho^{L-k})\,\zeta$, e un prefisso che contiene un
errore ha valore $\zeta$.

`````

La simulazione etichetta una soluzione a sei passaggi che sbaglia al terzo, in
un modello in cui ogni passaggio riesce nel 90% dei casi e, dopo un errore, il
totale torna per caso nel 5%; per ogni passaggio confronta il valore esatto con
le due stime a otto completamenti.

```python
import random

random.seed(7)
L = 6               # passaggi di una soluzione
PASSO_OK = 0.9      # probabilita' che un passaggio riesca, se i precedenti sono giusti
PER_CASO = 0.05     # dopo un errore non si recupera, ma il totale puo' tornare per caso
COMPLETAMENTI = 8   # completamenti per passaggio
PRIMO_ERRORE = 3    # la soluzione sotto esame sbaglia al terzo passaggio


def completa(passaggi_giusti, con_errore):
    """Un completamento: riparte dal prefisso e dice se arriva al totale giusto."""
    if con_errore:
        return random.random() < PER_CASO
    for _ in range(L - passaggi_giusti):
        if random.random() > PASSO_OK:
            return random.random() < PER_CASO
    return True


def valore_esatto(k, con_errore):
    if con_errore:
        return PER_CASO
    return PASSO_OK ** (L - k) + (1 - PASSO_OK ** (L - k)) * PER_CASO


print("passaggio  esatto  stima soft  stima hard")
for k in range(1, L + 1):
    con_errore = k >= PRIMO_ERRORE
    esiti = [completa(k, con_errore) for _ in range(COMPLETAMENTI)]
    print(f"{k:9d}  {valore_esatto(k, con_errore):6.3f}  {sum(esiti) / COMPLETAMENTI:10.3f}  {int(any(esiti)):10d}")

print(f"completamenti per etichettare una soluzione: {L * COMPLETAMENTI}")
print(f"probabilita' che la stima hard salvi un prefisso sbagliato: {1 - (1 - PER_CASO) ** COMPLETAMENTI:.3f}")
```

```text
passaggio  esatto  stima soft  stima hard
        1   0.611       0.875           1
        2   0.673       0.750           1
        3   0.050       0.000           0
        4   0.050       0.125           1
        5   0.050       0.000           0
        6   0.050       0.000           0
completamenti per etichettare una soluzione: 48
probabilita' che la stima hard salvi un prefisso sbagliato: 0.337
```

```{figure} ../figures/verificatore-sui-passaggi.svg
:name: fig-verificatore-sui-passaggi
:alt: "Una soluzione a sei passaggi, disegnata come sei riquadri in fila che portano a un riquadro «totale giusto». Il terzo riquadro è in terracotta: è il primo passaggio sbagliato. Sotto il totale, un cerchio verde scuro con un segno di spunta dice che il verificatore sul risultato accetta, perché legge soltanto il totale. Sotto i passaggi, il verificatore sui passaggi assegna a ciascuno un valore con una barra: 0,611 e 0,673 per i due passaggi corretti, in verde scuro, e 0,050 per il terzo e per i tre che lo seguono, in terracotta: dal primo errore in poi il valore resta vicino a zero."
:width: 100%

Una soluzione che sbaglia al terzo passaggio e arriva al totale giusto per
caso. Il verificatore sul risultato la accetta; quello sui passaggi dà ai
passaggi dal terzo in poi un valore vicino a zero. I valori sono quelli esatti
di un modello in cui ogni passaggio riesce nel 90% dei casi e, dopo un errore,
il totale torna per caso nel 5%.
```

{numref}`fig-verificatore-sui-passaggi` mette accanto i due verificatori su
questa soluzione. I due passaggi giusti prendono valori di 0,611 e 0,673 e non
vicini a 1, perché il valore conta anche gli errori che il completatore può
commettere dopo; il terzo passaggio e quelli che lo seguono cadono a 0,05, la
probabilità del totale per caso. Un verificatore sui passaggi addestrato su
etichette di persone, come quello di Lightman, impara invece a dare ai passaggi
giusti un punteggio vicino a 1, perché la sua etichetta è la correttezza e non
il potenziale. La stima hard ha salvato il quarto passaggio per un solo
completamento fortunato su otto, e un caso così, con otto completamenti, si
presenta una volta su tre.

Su problemi veri Wang e colleghi usano le etichette così ottenute in due modi:
per scegliere fra soluzioni, e come ricompensa per un PPO che premia un
passaggio alla volta. Nella scelta il punteggio di una soluzione è il minimo
fra quelli dei suoi passaggi. Con tre modelli che scrivono le soluzioni (da 34
a 70 miliardi di parametri) e 256 soluzioni per problema, il verificatore
addestrato con le loro etichette automatiche, usato per tenere la soluzione
migliore, supera sia la self-consistency sia il verificatore sul risultato. Sul
secondo il vantaggio va da 0,7 a 1,4 punti percentuali su GSM8K e da 1,7 a 4,1
su MATH; gli autori lo attribuiscono al fatto che i problemi di MATH richiedono
più passaggi. Combinato con la self-consistency nel voto pesato, invece, lo
stesso verificatore perde su GSM8K da 0,8 a 1,2 punti rispetto a quando sceglie
da solo, mentre su MATH ne guadagna da 0,7 a 1,3; gli autori ne concludono che,
con un verificatore abbastanza forte per il compito, sommare i voti può
peggiorare la scelta {cite}`wang2024mathshepherd`. Lightman e colleghi, con il
loro verificatore sui passaggi, non ottengono dal voto pesato un miglioramento
apprezzabile {cite}`lightman2023verify`.

Le etichette ottenute con i completamenti hanno però un limite, che segue dal
loro misurare il potenziale e non la correttezza. Zhang e colleghi trovano che
i verificatori sui passaggi addestrati così riconoscono i passaggi sbagliati
peggio di quelli addestrati con etichette di persone o di un modello che fa da
giudice, e che scegliere la migliore fra $N$ soluzioni li fa sembrare migliori
di quanto siano, perché molte soluzioni arrivano al risultato giusto con
passaggi sbagliati, e un verificatore che le tollera viene premiato
{cite}`zhang2025lessons`.

## Quando il verificatore sbaglia, e quanto si paga cercando

Un verificatore addestrato è un modello, e sbaglia. L’errore che pesa non è
quello medio ma quello di coda: le risposte sbagliate che ricevono un punteggio
alto, cioè i falsi positivi della {doc}`matrice di
confusione </MachineLearning/metriche>`. Il best-of-N li cerca per costruzione,
perché tiene proprio la risposta di punteggio massimo, e più cresce $N$ più a
fondo pesca nella coda.

`````{tab} Elementare

Torna alle griglie di sudoku, ma ora chi le controlla non ha la penna: dà
un’occhiata a ciascuna e dice quanto gli sembra riempita con cura, con un voto.
Funziona, perché le griglie sbagliate hanno quasi sempre un’aria sciatta. Ne
esistono però di sbagliate che sembrano perfette: un numero fuori posto in un
angolo, e tutto il resto in ordine, con un’aria in media più curata di quella
delle giuste. Sono poche, e i loro voti stanno nella coda, cioè fra i voti più
alti e più rari. Con otto griglie sul tavolo è raro che una di queste sia fra
loro, e il voto più alto va quasi sempre a una giusta. Con mille griglie ce ne
sono di sicuro alcune, e quella col voto più alto ha buone probabilità di essere
proprio una di esse. Chi sceglie il massimo fra molti voti cerca, senza volerlo,
il difetto di chi controlla. Esiste dunque un numero di griglie oltre il quale
cercare ancora peggiora la scelta, e in una simulazione la scelta scende persino
sotto quella di una griglia presa a caso.

Sommare i voti regge meglio. Le griglie giuste sono tutte uguali fra loro e i
loro voti si accumulano sulla stessa soluzione; le sbagliate sbagliano ciascuna
a modo suo, e le poche che sembrano perfette portano un voto soltanto ciascuna.
[Il massimo fra molti voti dipende dalla coda, la somma dei voti
no]{.pt-matita}. Se invece moltissime griglie sbagliano nello stesso modo, e
chi controlla non le riconosce, i loro voti si sommano sulla stessa svista e
nemmeno la somma salva la scelta, per quante griglie si guardino. Con la penna
il problema non c’è: il controllo esatto non si lascia ingannare, ma per quasi
tutti i problemi veri la penna non esiste.

`````

`````{tab} Superiore

Sia $\xi \sim \mathcal{N}(0, 1)$ il rumore del verificatore. Il punteggio
grezzo vale $s = \xi + \mu$ per una risposta giusta, $s = \xi$ per una
sbagliata e $s = \xi + \delta$ per una sbagliata convincente; le convincenti
sono una quota $\psi$ delle sbagliate. Se $p$ è la probabilità di rispondere
giusto, in $N$ campioni le giuste sono circa $pN$ e le convincenti $\psi(1 -
p)N$: con $N$ piccolo questo numero atteso è sotto 1 e spesso non ne compare
nessuna, con $N$ grande ne compaiono sempre. Il massimo fra $pN$ gaussiane
standard cresce come $\sqrt{2 \ln (pN)}$, quello fra le convincenti come
$\sqrt{2 \ln (\psi(1 - p)N)}$, e la differenza fra le due radici tende a zero
al crescere di $N$: a decidere è la differenza delle medie. A rumore
indipendente, con $\psi > 0$ e $p < 1$ fissi, se $\delta > \mu$ la probabilità
che il best-of-N scelga una risposta convincente tende a 1 al crescere di $N$,
e l’accuratezza del problema tende a 0.

Nel voto pesato, invece, con un punteggio $v_i$ limitato in $[0, 1]$ (nel
programma $v_i = \sigma(s_i - \mu/2)$, la sigmoide del punteggio grezzo
centrata a metà fra le medie delle sbagliate e delle giuste) un campione
sbagliato aggiunge al più 1 al peso della propria risposta. Per la legge dei
grandi numeri, con campioni indipendenti, $\frac{1}{N}\sum_i \mathbb{1}[a_i =
a]\, v_i$ converge al valore atteso $\mathbb{E}\big[\mathbb{1}[a_i = a]\,
v_i\big]$: vince la risposta che porta più punteggio atteso, e le code non
decidono. Il limite resta quello del verificatore. Se una risposta sbagliata
raccoglie più punteggio atteso di quella giusta, perché è molto più frequente,
nessun $N$ cambia l’esito di quel problema, e l’accuratezza media su molti
problemi si ferma sotto il pass@$N$ del verificatore esatto.

`````

Il programma costruisce questo mondo: 2000 problemi, ciascuno con una
probabilità di successo diversa, 1024 soluzioni per problema, un verificatore
che alza il punteggio delle giuste di $\mu = 1$ e una quota $\psi = 2\%$ di
sbagliate convincenti, il cui punteggio sale di $\delta = 3$. Nel codice sono
`MU`, `SALTO` e `QUOTA`. Sono assunzioni scelte per mostrare il meccanismo, e
non la misura di un verificatore vero. La simulazione confronta quattro regole
al crescere di $N$, accanto al costo della scelta misurato con la divergenza di
Kullback-Leibler in nat (l’unità dei logaritmi naturali), e mette poi la
formula di quel costo a confronto con il calcolo esatto su dieci e su 200 000
esiti possibili.

```python
import numpy as np

rng = np.random.default_rng(0)
P, NMAX = 2000, 1024               # problemi, campioni per problema
MU = 1.0                           # di quanto il verificatore alza in media il punteggio delle risposte giuste
QUOTA, SALTO = 0.02, 3.0           # quota delle sbagliate "convincenti" e di quanto il loro punteggio sale
SBAGLIATE = np.cumsum([0.5, 0.2, 0.15, 0.1, 0.05])   # come si ripartiscono le cinque risposte sbagliate

p = rng.random(P) ** 1.5                              # probabilita' di rispondere giusto, per problema
u = rng.random((P, NMAX, 4))
giusta = u[:, :, 0] < p[:, None]
risposta = np.where(giusta, 0, 1 + np.searchsorted(SBAGLIATE, u[:, :, 1]))   # 0 = giusta, 1..5 = sbagliate
convincente = (~giusta) & (u[:, :, 2] < QUOTA)
z = np.sqrt(-2 * np.log(1 - u[:, :, 3])) * np.cos(2 * np.pi * rng.random((P, NMAX)))   # rumore normale
punteggio = z + MU * giusta + SALTO * convincente


def esiti(N):
    """Quota di problemi risolti con le prime N soluzioni, secondo quattro regole."""
    r, s = risposta[:, :N], punteggio[:, :N]
    spareggio = rng.random((P, 6)) * 1e-6              # spareggio casuale fra risposte a pari somma
    voti = np.stack([(r == a).sum(axis=1) for a in range(6)], axis=1)
    f = 1 / (1 + np.exp(-(s - MU / 2)))                # il punteggio, letto come una probabilita'
    pesi = np.stack([(f * (r == a)).sum(axis=1) for a in range(6)], axis=1)
    return ((r == 0).any(axis=1).mean(),                              # esiste una giusta (verificatore esatto)
            ((voti + spareggio).argmax(axis=1) == 0).mean(),          # maggioranza
            (r[np.arange(P), s.argmax(axis=1)] == 0).mean(),          # best-of-N
            ((pesi + spareggio).argmax(axis=1) == 0).mean())          # voto pesato


print("   N  esatto  maggioranza  best-of-N  voto pesato  KL (nat)")
for N in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
    a, b, c, d = esiti(N)
    print(f"{N:4d}  {a:6.3f}  {b:11.3f}  {c:9.3f}  {d:11.3f}  {np.log(N) - (N - 1) / N:8.2f}")
print(f"risposta sola giusta: {giusta.mean():.3f}, sbagliate convincenti: {convincente.sum() / (~giusta).sum():.3f}")

# La formula del costo KL del best-of-N, confrontata con il calcolo esatto su ESITI esiti
# equiprobabili e ordinati: coincide quando gli esiti sono moltissimi, altrimenti la supera.
for ESITI in (10, 200_000):
    rango = np.arange(1, ESITI + 1)
    for N in (2, 16, 64):
        q = (rango / ESITI) ** N - ((rango - 1) / ESITI) ** N   # probabilita' che il migliore di N abbia quel rango
        q = q[q > 0]
        print(f"{ESITI:6d} esiti, N = {N:2d}: KL esatta {np.sum(q * np.log(q * ESITI)):.4f}, "
              f"formula {np.log(N) - (N - 1) / N:.4f}")
```

```text
   N  esatto  maggioranza  best-of-N  voto pesato  KL (nat)
   1   0.401        0.401      0.401        0.401      0.00
   2   0.544        0.404      0.469        0.469      0.19
   4   0.665        0.445      0.515        0.508      0.64
   8   0.780        0.496      0.571        0.562      1.20
  16   0.856        0.512      0.565        0.591      1.84
  32   0.900        0.515      0.565        0.594      2.50
  64   0.936        0.517      0.523        0.593      3.17
 128   0.963        0.516      0.469        0.592      3.86
 256   0.975        0.516      0.368        0.595      4.55
 512   0.982        0.515      0.300        0.594      5.24
1024   0.988        0.513      0.244        0.591      5.93
risposta sola giusta: 0.399, sbagliate convincenti: 0.020
    10 esiti, N =  2: KL esatta 0.1893, formula 0.1931
    10 esiti, N = 16: KL esatta 1.7331, formula 1.8351
    10 esiti, N = 64: KL esatta 2.2935, formula 3.1745
200000 esiti, N =  2: KL esatta 0.1931, formula 0.1931
200000 esiti, N = 16: KL esatta 1.8351, formula 1.8351
200000 esiti, N = 64: KL esatta 3.1745, formula 3.1745
```

Il best-of-N sale da 0,401 con una sola risposta a 0,571 con otto, poi scende, e
a 1024 soluzioni vale 0,244, cioè meno che con una risposta sola. La maggioranza si
ferma poco sopra 0,51, e il voto pesato sale a 0,59 e ci resta. Con il
verificatore esatto la quota arriva a 0,988: la distanza fra quella colonna e le
altre è ciò che si perde non avendo un verificatore esatto.

La colonna KL è la divergenza di Kullback-Leibler
$D_{\mathrm{KL}}(\pi_{\text{bon}} \,\|\, \pi_\theta)$ fra la distribuzione
delle soluzioni che il best-of-N sceglie e quella del modello, calcolata sulle
soluzioni e non sulle sole risposte finali. Quando i punteggi sono continui, e
due soluzioni non ne hanno mai uno uguale, vale $\log N - (N-1)/N$; con pochi
esiti possibili la stessa espressione è soltanto un limite superiore
{cite}`beirami2025theoretical`, e con dieci esiti e $N = 64$ la divergenza vera
è 2,29 nat contro i 3,17 della formula. Gao e colleghi misurano con
$\kappa = \sqrt{D_{\mathrm{KL}}}$ quanto ci si allontana dal modello quando si
ottimizza contro un punteggio approssimato, e trovano che per il best-of-N il
punteggio vero è una parabola in $\kappa$ rivolta verso il basso, che sale,
tocca un massimo e poi scende. Nel loro esperimento il punteggio «vero» è
quello di un modello di ricompensa più grande, che fa le veci delle persone
{cite}`gao2023scaling`. È la curva a gobba che la {doc}`sezione sui limiti del
segnale di ricompensa </Transformers/post-training>` ha visto per il rinforzo,
dove il termine che fa scendere la curva cresce come $\kappa\log\kappa$ invece
che come $\kappa^2$: qui la stessa gobba si ottiene cercando fra le risposte
invece di addestrare, e oltre un certo $N$ cercare ancora fa male. Con un
verificatore vero da 6 miliardi di parametri, Cobbe e colleghi vedono la stessa
forma, con l’accuratezza che sale fino a circa 400 soluzioni per problema e poi
scende, e gli autori la attribuiscono al rischio di trovare soluzioni
avversarie che ingannano il verificatore {cite}`cobbe2021training`. Lightman e
colleghi trovano che, per i problemi più facili, il verificatore sul risultato
peggiora un poco al crescere delle soluzioni, mentre quello sui passaggi resta
stabile {cite}`lightman2023verify`.

Contro questo errore si somma invece di prendere il massimo, quando le risposte
si possono confrontare e il verificatore non è abbastanza forte per il compito,
e si ferma $N$ prima della gobba. Nella scelta fra $N$ risposte può aiutare
anche un verificatore sui passaggi, che nel confronto di Lightman non cede. Si
riaddestra il verificatore sui suoi errori: Lightman e colleghi mostrano a chi
etichetta le soluzioni sbagliate che il loro verificatore giudica convincenti.
In un esperimento su scala ridotta, in cui le etichette le dà il loro
verificatore più grande al posto delle persone, questa scelta rende i dati
circa 2,6 volte più efficienti, cioè per la stessa accuratezza ne servono meno
{cite}`lightman2023verify`. E dove un controllo esatto esiste, si usa quello.
La ricetta di DeepSeek-R1 lo fa per il rinforzo: per DeepSeek-R1-Zero,
addestrato sui compiti di ragionamento con il solo rinforzo, gli autori
rinunciano ai modelli di ricompensa appresi, sul risultato o sui passaggi,
perché li ritengono esposti al reward hacking (il modello addestrato impara a
sfruttarne i difetti) nell’addestramento su larga scala, e perché riaddestrarli
costa. Quanto al verificatore sui passaggi, lo dicono capace di riordinare bene
le $N$ risposte migliori, e gli trovano tre difficoltà: definire che cosa sia
un passaggio; stabilire se un passaggio intermedio sia giusto, perché le
etichette date da un modello possono non essere soddisfacenti e quelle date da
persone non crescono con la scala; e il reward hacking, con il costo di
riaddestrarlo {cite}`guo2025deepseek`. Come si costruiscono ricompense che non
si lasciano ingannare, e che cosa succede quando il controllo è un programma,
lo racconta la sezione sul {doc}`rinforzo con ricompense verificabili
<rinforzo-verificabile>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Controllare una risposta costa spesso molto meno che trovarla: una griglia di
  sudoku si controlla guardando 243 caselle, e per riempire quella difficile
  del programma ne sono servite quindicimila volte tante. Un verificatore dà un
  punteggio a una risposta, ed è esatto come la penna oppure appreso come
  un’occhiata.
- Fra più risposte puoi tenere quella dal punteggio più alto (best-of-N) oppure
  farle votare tutte con un peso uguale al punteggio. Contare i fogli e tenere
  il voto più alto sono i due estremi, e il voto pesato sta in mezzo; si
  possono contare, però, solo risposte che coincidono, come i numeri.
- Giudicare soltanto il risultato lascia passare le strade sbagliate che
  arrivano a un totale giusto; giudicare ogni riga le vede, ma costa uno
  scontrino per riga. I voti delle righe si possono avere senza persone, facendo
  ripartire altri da ciascuna e contando quanti arrivano al totale giusto; il
  voto dice che da lì si può ancora arrivare. Il totale giusto esiste solo
  per gli esercizi, e i voti raccolti lì insegnano a un controllore a darli da
  solo.
- Più si cerca con un controllore che può sbagliare, più si trovano i suoi
  errori: il voto più alto dipende dalla coda e la somma dei voti no, ma
  nemmeno la somma salva la scelta quando molte risposte sbagliano nello stesso
  modo.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un verificatore $v(x, y)$ è esatto o appreso, e controllare costa meno che
  produrre quando $R(x, y)$ si calcola più in fretta di quanto si cerchi $y$.
  Quando le risposte finali cadono in un insieme fisso, la maggioranza, il voto
  pesato $\arg\max_a \sum_i \mathbb{1}[a_i = a]\,v_i$ e il best-of-N sono lo
  stesso voto con pesi $\varphi(v_i)$ diversi; se non coincidono mai, il voto
  pesato si riduce al best-of-N.
- Il verificatore sul risultato si addestra su $\mathbb{1}[a = a^\star]$ e dà
  etichetta 1 anche a strade sbagliate; quello sui passaggi usa $c_k$ fino al
  primo errore e punteggio $\prod_k v_k$ (o $\min_k v_k$, che non penalizza la
  lunghezza). Le etichette senza persone sono stime Monte Carlo del valore
  $V(x, u_{\le k})$ (soft) o della sua versione hard, distorta verso l’alto ma
  usata in pratica con risultati simili, e misurano il potenziale di un
  passaggio e non la sua correttezza.
- Il best-of-N costa al più $\log N - (N-1)/N$ nat, con uguaglianza per
  punteggi continui, e nell’esperimento di Gao il punteggio vero è una parabola
  rovesciata in $\kappa = \sqrt{D_{\mathrm{KL}}}$. A rumore indipendente, con
  $\psi > 0$, $p < 1$ e $\delta > \mu$, l’accuratezza del best-of-N tende a 0;
  il voto pesato, al crescere di $N$, sceglie la risposta con più punteggio
  atteso, le code non decidono, e il limite resta quello del verificatore.
```
`````

Fin qui il verificatore ha scelto fra risposte già scritte, e il suo errore
pesa tanto più quante più sono le risposte fra cui sceglie. Il passo successivo
lo porta dentro la scrittura, a giudicare i passaggi mentre il modello li
produce, e chiede di decidere dove conviene {doc}`spendere il calcolo
<spendere-il-calcolo>`.
