---
titolo_ricerca: "Diffusione discreta: generare testo con i simboli"
descrizione: "Come si applica la diffusione a dati fatti di simboli come il
  testo: cancellare un simbolo invece di sporcarlo, l'obiettivo di addestramento
  e il prezzo."
---
# Quando lo stato è fatto di simboli: diffondere il testo

Chi risolve un sudoku non riempie la griglia da sinistra a destra e dall'alto
in basso. In una riga ogni cifra può comparire una volta sola: una cifra
scritta viene esclusa dalle altre caselle della riga, e alcune di queste
rimangono con una sola possibilità. Il giocatore riempie per prime queste
caselle, le più vincolate; da ogni cifra scritta ricava nuovi vincoli, e cerca
di nuovo la casella più determinata fra quelle rimaste. L'ordine non è fissato
in anticipo: lo stabilisce la griglia, un passo alla volta, e cambia da una
partita all'altra.

Un modello linguistico ordinario procede in modo opposto: è
**autoregressivo**, cioè scrive una parola dopo l'altra, da sinistra a destra,
e non torna sul testo già scritto. Il metodo funziona benissimo, ma ha due
conseguenze che pesano nell'uso di ogni giorno. La prima è il tempo: per
scrivere mille parole servono mille passaggi nella rete, uno per parola. La
seconda riguarda il riempimento di un buco in mezzo a un testo già scritto. La
rete legge soltanto le parole che precedono il buco; per mostrarle anche
quelle che seguono bisogna spostarle prima del buco, con un addestramento e un
formato appositi, il cosiddetto *fill-in-the-middle*
{cite}`bavarian2022efficient`.

La diffusione promette di superare entrambi i limiti, ma sul testo non si
applica così com'è, e serve un altro modo di rovinare i dati. Quello che si è
affermato ricorda il sudoku: il testo non si scrive più in un ordine fisso, e
le posizioni si possono riempire a partire da quelle più determinate.

## Rovinare un simbolo: cancellarlo

`````{tab} Elementare

A una parola non si può aggiungere un pizzico di rumore. Che cosa le si può
fare, allora, per rovinarla per gradi, come si fa con un'immagine? Sono state
provate tre risposte, e una sola ha funzionato bene.

*Sostituirla con un'altra a caso.* Con una certa probabilità si scambia ogni
parola con una qualunque del vocabolario, e facendo crescere quella probabilità
si arriva a un testo del tutto casuale. Il metodo funziona, ma è scomodo: chi
deve ripulire il testo non sa quali parole siano state cambiate e quali no, e
oltre a ricostruire le parole sbagliate deve capire quali sono.

*Spostarla verso le parole vicine.* Questo metodo ha senso quando i simboli
hanno un ordine, come i livelli di grigio di un pixel quando sono in numero
finito. Sui testi lo si è provato spostando ogni token, cioè ogni pezzo di
parola, verso quelli che una rete considera simili, e non ha aiutato: è andato
appena meglio della sostituzione a caso su una raccolta di testi, e peggio su
un'altra. Che «gatto» somigli a «gatta» più che a «treno» è vero, ma questa
somiglianza non si è rivelata un buon criterio per rovinare il testo.

*Cancellarla.* Al posto della parola si mette un segnaposto, che dice soltanto
«qui c'era qualcosa, e non sai che cosa». Man mano che il tempo avanza si
cancella una frazione sempre più grande delle parole, finché resta una fila di
soli segnaposti. Questa è la strada che si è affermata, perché [chi ripulisce
sa dove guardare]{.pt-matita}: le parole rimaste sono quelle vere e non vanno
toccate, e il lavoro consiste nel ricostruire quelle cancellate, che il modello
riconosce dal segnaposto rimasto al loro posto.

Riempire i buchi di un testo non è un compito nuovo: a partire dal 2018, quando
la diffusione era ancora una curiosità per specialisti, una generazione di
modelli linguistici è stata addestrata proprio su questo. Rispetto a quei
modelli, la diffusione cambia due dettagli. Il primo è la frazione di parole
cancellate, che allora era fissa e adesso si sorteggia fra zero e tutto. Il
secondo è una procedura per generare un testo partendo da una fila di soli
segnaposti, invece di limitarsi a riempire i buchi di un testo dato.

`````

`````{tab} Superiore

Il processo in avanti si definisce con una matrice di transizione $\mathbf{Q}_t$
sul vocabolario, che agisce in modo indipendente su ogni posizione:
$q(x_t \mid x_{t-1}) = \operatorname{Cat}(x_t; \mathbf{Q}_t\,
\mathbf{e}_{x_{t-1}})$. Si tratta di una catena di Markov sui simboli, nel
senso della {doc}`sezione di matematica </Matematica/catene-di-markov>`, e a
ciascuna scelta di $\mathbf{Q}_t$ corrisponde una famiglia di processi:

- **uniforme**: con probabilità $\beta_t$ il simbolo diventa un simbolo
  qualsiasi del vocabolario. La distribuzione stazionaria è quella uniforme.
- **ordinale**: la transizione favorisce i simboli vicini, e ha senso soltanto
  su alfabeti dotati di una metrica (pixel quantizzati, note musicali). Sul
  testo, D3PM (il lavoro di Austin e colleghi) prova invece la vicinanza nello
  spazio degli embedding (*nearest neighbor*): il risultato è appena migliore
  di quello uniforme su text8 e peggiore su LM1B. In quest'ultimo caso la
  perplessità vale $149{,}5$ contro il $137{,}9$ della transizione uniforme,
  mentre con la transizione assorbente scende a $76{,}9$.
- **assorbente**: con probabilità $\beta_t$ il simbolo diventa il simbolo
  speciale $\texttt{[MASK]}$, da cui non si esce più. La distribuzione
  stazionaria è concentrata sulla sequenza di soli $\texttt{[MASK]}$.

Si è imposta la terza variante, quella assorbente, per una ragione strutturale:
[lo stato $\mathbf{x}_t$ dichiara quali posizioni sono state
corrotte]{.pt-matita}.
Ne segue che la posteriore $q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)$ è
una delta su tutte le posizioni non mascherate, che restano fisse, e che il
modello deve imparare soltanto le posizioni mascherate. Con la transizione
uniforme, invece, nessuna posizione è al sicuro: il modello deve inferire anche
*dove* è avvenuta la corruzione, e l'obiettivo variazionale è molto più
rumoroso. La fattorizzazione per posizione, da sola, non distingue fra le tre
varianti: discende dall'indipendenza per posizione del processo in avanti, e
non dalla scelta di $\mathbf{Q}_t$ {cite}`austin2021structured`.

Per la variante assorbente il nucleo di perturbazione ha una forma chiusa,
indipendente per posizione:

$$
q(x_t^{(i)} \mid x_0^{(i)}) =
\alpha_t\,\delta_{x_0^{(i)}} + (1-\alpha_t)\,\delta_{\texttt{[MASK]}},
$$

cioè ogni posizione resta intatta con probabilità $\alpha_t$ ed è mascherata
con probabilità $1-\alpha_t$, indipendentemente dalle altre. È l'analogo del
campionamento *simulation-free* del caso continuo: per ottenere $\mathbf{x}_t$
non serve simulare la catena passo dopo passo, basta campionare una maschera.

`````

## L'obiettivo si riduce a una cosa già nota

`````{tab} Elementare

Per addestrare il modello si prende una frase, si sorteggia quanta parte
cancellarne e la si cancella; poi si chiede al modello di indovinare le parole
mancanti, e lo si punisce in proporzione a quanto sbaglia. Non serve
nient'altro: per ogni posizione cancellata il modello risponde a una domanda a
scelta multipla, in cui le risposte possibili sono le parole del vocabolario.

Il calcolo conferma che basta questo. Si scrive la formula che misura quanto
il modello è bravo, la si sviluppa e la si semplifica fin dove si può: alla
fine non restano rumori gaussiani, punteggi da imparare o equazioni
differenziali, ma soltanto [la somma degli errori sulle posizioni cancellate,
ciascuno moltiplicato per un peso]{.pt-matita}.

Il peso però conta, e il suo andamento si spiega. Quando quasi tutto il
testo è cancellato, indovinare una parola è quasi impossibile, e ogni singola
risposta vale poco; quando è cancellata una parola sola, il contesto la
determina quasi del tutto, e sbagliarla è un errore grave. Il peso che esce dal
calcolo segue proprio questo andamento: è piccolo quando le parole cancellate
sono molte, grande quando sono poche.

`````

`````{tab} Superiore

Per la variante assorbente il limite variazionale si riduce a una forma
notevolmente semplice. Detto $\mathcal{M}_t$ l'insieme delle posizioni
mascherate al tempo $t$, la perdita è

$$
\mathcal{L} = \mathbb{E}_{t\sim\mathcal{U}[0,1]}\,
\mathbb{E}_{\mathbf{x}_t}\left[
\frac{-\alpha_t'}{1-\alpha_t}
\sum_{i\in\mathcal{M}_t}
-\log p_\theta\big(x_0^{(i)}\mid \mathbf{x}_t\big)\right],
$$

cioè una cross-entropia sulle sole posizioni mascherate, pesata da un fattore
che dipende soltanto dal **programma di mascheramento** (*masking schedule*),
la legge con cui decresce nel tempo la probabilità che una posizione
sopravviva {cite}`sahoo2024simple,shi2024simplified`. Quanto al segno, il
programma scende da $\alpha_0=1$ a $\alpha_1=0$, quindi $\alpha_t'$ è negativa
e il coefficiente $-\alpha_t'/(1-\alpha_t)$ è positivo, come deve essere in una
perdita composta da termini positivi.

Con il programma lineare, $\alpha_t = 1-t$, il peso vale $1/t$, e la somma
contiene in media $tL$ termini, dove $L$ è la lunghezza della sequenza: i due
fattori si compensano, e la perdita divisa per $L$ è la cross-entropia media
sulle posizioni mascherate. La rete non deve predire le posizioni non
mascherate, perché le copia dall'ingresso. Nella perdita non compaiono né il
punteggio né una divergenza fra gaussiane: [il modello risolve una
classificazione sul vocabolario, posizione per posizione]{.pt-matita}.

Questa forma mostra il legame con il **modellamento mascherato del
linguaggio** (*masked language modeling*) di BERT {cite}`devlin2019bert`: a
meno del peso, la perdita di BERT è la stessa somma, valutata a un solo valore
di $t$ invece che su tutti. BERT, però, seleziona il $15\%$ delle posizioni e
ne sostituisce con $\texttt{[MASK]}$ soltanto i quattro quinti; un decimo viene
sostituito con un simbolo casuale e un decimo resta intatto, e la perdita si
calcola su tutti e tre i gruppi. La frazione effettivamente mascherata è quindi
il $12\%$, e fra le posizioni da predire ce ne sono alcune che non sono
mascherate.

Un modello di diffusione mascherata è dunque un BERT addestrato su tutte le
frazioni di maschera e con le posizioni scelte sempre mascherate, dotato in più
di una procedura di campionamento che lo trasforma in un generatore.
Già Austin e colleghi osservano che BERT è un modello di diffusione a un passo
{cite}`austin2021structured`. L'equivalenza per ogni frazione di maschera, con
la perdita pesata, si deve a Sahoo e colleghi e a Shi e colleghi
{cite}`sahoo2024simple,shi2024simplified`, e mette a disposizione della
diffusione il lavoro svolto sull'addestramento mascherato dal 2018 in poi.

Esiste anche una formulazione a tempo continuo che ricalca fedelmente il caso
gaussiano {cite}`lou2024discrete`. Al posto del gradiente della log-densità
compare il rapporto fra le probabilità di stati vicini,
$p_t(\mathbf{y})/p_t(\mathbf{x})$, dove $\mathbf{y}$ differisce da
$\mathbf{x}$ in una sola posizione. Il rapporto è la controparte discreta del
punteggio: dove non si può derivare, si divide. Il processo è una catena di
Markov a tempo continuo, descritta dalla sua matrice generatrice, e l'obiettivo
che stima il rapporto, la *score entropy*, è una divergenza di Bregman anziché
una perdita quadratica:

$$
\mathcal{L}_{\mathrm{SE}} = \mathbb{E}_{\mathbf{x}\sim p}
  \sum_{\mathbf{y}\neq\mathbf{x}} w_{\mathbf{x}\mathbf{y}}
  \Big(s_\theta(\mathbf{x})_{\mathbf{y}}
  - \frac{p(\mathbf{y})}{p(\mathbf{x})}\log s_\theta(\mathbf{x})_{\mathbf{y}}
  + K\Big(\frac{p(\mathbf{y})}{p(\mathbf{x})}\Big)\Big),
\qquad K(a) = a(\log a - 1),
$$

dove $s_\theta(\mathbf{x})_{\mathbf{y}} > 0$ è la stima del rapporto
$p(\mathbf{y})/p(\mathbf{x})$ e i $w_{\mathbf{x}\mathbf{y}} \ge 0$ sono pesi.
Ogni addendo è non negativo e si annulla solo quando la stima è esatta. Il
rapporto vero, però, non è noto: come nel caso gaussiano, lo si sostituisce con
quello del nucleo di perturbazione condizionato a $\mathbf{x}_0$ (la versione
*denoising*), e la sostituzione cambia la perdita soltanto per una costante.

`````

## Il prezzo del parallelismo

Questa famiglia promette di riempire le posizioni in parallelo, invece che
una alla volta. Il vantaggio è reale, ma ha
un costo preciso, che si può misurare su un linguaggio abbastanza piccolo da
poterne elencare tutte le frasi.

```python
import itertools
from collections import Counter
import numpy as np

# Un linguaggio di quattro parole: tre bit, e il numero di uni deve essere
# pari. Ogni bit da solo e' cinquanta e cinquanta, ogni coppia di bit e'
# indipendente, ma i tre insieme sono legatissimi: due qualsiasi decidono
# il terzo.
L = 3
LINGUA = [w for w in itertools.product((0, 1), repeat=L) if sum(w) % 2 == 0]
print(LINGUA)                # -> [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]

MASCHERA = -1

def probabilita_di_uno(stato, i):
    """p(bit i = 1 | quello che si e' gia' scoperto), per enumerazione."""
    compatibili = [w for w in LINGUA
                   if all(s == MASCHERA or w[j] == s
                          for j, s in enumerate(stato))]
    return sum(1 for w in compatibili if w[i] == 1) / len(compatibili)

def campiona(passi, n=20000):
    rng = np.random.default_rng(0)
    fuori = []
    for _ in range(n):
        stato = [MASCHERA] * L
        ordine = list(rng.permutation(L))
        # le posizioni si scoprono a gruppi: `passi` gruppi in tutto
        quanti = [L // passi + (1 if k < L % passi else 0) for k in range(passi)]
        for q in quanti:
            gruppo = [ordine.pop() for _ in range(q)]
            # tutte insieme, ciascuna dalla propria probabilita' condizionata
            scelte = {i: int(rng.random() < probabilita_di_uno(stato, i))
                      for i in gruppo}
            for i, v in scelte.items():
                stato[i] = v
        fuori.append(tuple(stato))
    return fuori

for passi in (1, 2, 3):
    conta = Counter(campiona(passi))
    n = sum(conta.values())
    valide = sum(v for w, v in conta.items() if sum(w) % 2 == 0) / n
    freq = sorted(v / n for v in conta.values())
    print(f"passi {passi}: valide {valide:.3f}, risultati diversi"
          f" {len(conta)}, dal {freq[0]:.3f} al {freq[-1]:.3f}")
# -> passi 1: valide 0.499, risultati diversi 8, dal 0.123 al 0.129
# -> passi 2: valide 1.000, risultati diversi 4, dal 0.249 al 0.252
# -> passi 3: valide 1.000, risultati diversi 4, dal 0.249 al 0.252
```

`````{tab} Elementare

Con tre caselle che possono valere zero o uno, cioè tre bit, le combinazioni
possibili sono otto, e la regola del numero pari di uni ne ammette quattro:
sono le parole del linguaggio. Guardando un bit alla volta il legame non si
vede, perché ciascuno, preso da solo, vale zero o uno al cinquanta e cinquanta.
Non si vede neppure guardando due bit insieme: sapere quanto vale uno dei due
non cambia le probabilità dell'altro. Il legame c'è soltanto fra tutti e tre:
due bit qualsiasi decidono il terzo. Ad esempio, se le prime due
caselle valgono uno e zero, la terza deve valere uno, altrimenti gli uni
sarebbero dispari.

Riempire le tre posizioni in un colpo solo, sorteggiando ciascuna con la
propria probabilità, equivale a lanciare tre monete: può uscire una qualunque
delle otto combinazioni. La simulazione infatti le trova tutte e otto, con la
stessa frequenza, fra $0{,}123$ e $0{,}129$, e metà delle parole generate non
appartiene al linguaggio: il modello ha dimenticato la regola. Eppure non ha
sbagliato nessun calcolo, perché ogni singola probabilità era giusta; ha
sbagliato a usarle tutte insieme. Una volta scritti due bit, il terzo non è più
al cinquanta e cinquanta, perché la regola lo decide; se si riempie tutto in un
colpo solo, questo cambiamento non fa in tempo ad avvenire.

Con due passi il problema sparisce. Le prime due caselle si
possono scoprire insieme, perché due bit senza il terzo non dicono niente l'uno
dell'altro, e sorteggiarli nello stesso momento non viola nessuna regola. La
terza casella, invece, dipende da tutte e due, e quando arriva il suo turno le
altre sono già scritte. Il risultato contiene soltanto parole valide, ciascuna
con frequenza di un quarto.

Il linguaggio a tre bit mostra in piccolo il compromesso della diffusione sui
simboli, che vale in generale: [il numero di passi necessari dipende meno dalla
lunghezza del testo che da quanto le parti si condizionano a
vicenda]{.pt-matita}.
Dove il testo è prevedibile se ne può scrivere molto in parallelo; dove ogni
parola cambia il senso delle altre, servono di nuovo molti passi. Un modello
che promette mille parole in dieci passaggi scommette che il testo sia in gran
parte prevedibile, e qualche volta la scommessa si perde.

Conta anche l'ordine: si possono scoprire per prime le posizioni su cui il
modello ha meno dubbi, cioè le caselle che le altre hanno già quasi
determinato, come fa chi risolve un sudoku.

Il risparmio di tempo, inoltre, non è completo. Un modello che scrive una
parola alla volta conserva il lavoro già fatto sulle parole precedenti e non lo
ripete; un modello a diffusione, invece, a ogni passo rilegge da capo la frase
intera. Dieci passi su mille parole convengono, perché sono dieci letture
invece di mille, e il guadagno riguarda il tempo di attesa più che il calcolo
totale. Cento passi su cento parole, al contrario, non convengono affatto: le
letture sono tante quante le parole, come per chi scrive una parola alla volta,
ma ognuna riguarda la frase intera. Per questo i modelli più recenti scrivono a
blocchi: dentro un blocco riempiono i buchi come in un sudoku, da un blocco al
successivo procedono da sinistra a destra, e conservano il lavoro fatto sui
blocchi già scritti.

`````

`````{tab} Superiore

Il fenomeno che la simulazione mostra prende il nome di **fattorizzazione
indipendente del passo parallelo**. Il modello stima, per ogni posizione
mascherata, la marginale condizionata $p_\theta(x^{(i)}\mid\mathbf{x}_t)$, e
scoprire insieme un gruppo di $k$ posizioni equivale a campionare dal prodotto

$$
\prod_{i\in G} p_\theta\big(x^{(i)}\mid\mathbf{x}_t\big)
\;\neq\;
p_\theta\big(\{x^{(i)}\}_{i\in G}\mid\mathbf{x}_t\big) ,
$$

che coincide con la distribuzione congiunta solo se le posizioni del gruppo
sono condizionatamente indipendenti dato $\mathbf{x}_t$. Nel linguaggio di
parità non lo sono, e il prodotto delle marginali è la distribuzione uniforme
su $\{0,1\}^3$: la simulazione la riproduce, con una frazione di parole valide
pari a $0{,}499$ e otto stati con la stessa frequenza invece di quattro.

La quantità che governa l'errore è la **multi-informazione** (*total
correlation*) del gruppo scoperto insieme, condizionata a ciò che è già noto,
cioè la divergenza fra la congiunta e il prodotto delle sue marginali,

$$
\mathrm{TC}\big(G \mid \mathbf{x}_t\big) =
\sum_{i\in G} H\big(x^{(i)} \mid \mathbf{x}_t\big)
- H\big(\{x^{(i)}\}_{i\in G} \mid \mathbf{x}_t\big) .
$$

[Scoprire in parallelo è esatto quando quella quantità è nulla, e l'errore
cresce con essa]{.pt-matita}. Per due sole posizioni la multi-informazione
coincide con l'informazione mutua; con tre o più posizioni non si riduce a
nessuna somma di informazioni mutue a coppie. Il linguaggio di parità lo mostra
nel modo più netto: ogni coppia di bit ha informazione mutua nulla, mentre le
tre posizioni insieme hanno multi-informazione di un bit. Per questo due passi
bastano, se il primo scopre una coppia e il secondo il bit restante, mentre uno
solo non basta.

Il legame con l'errore è anche quantitativo: con un modello perfetto,
campionare il gruppo dal prodotto delle marginali invece che dalla congiunta
comporta una divergenza di Kullback-Leibler pari a
$D_{\mathrm{KL}}\big(p(\cdot\mid\mathbf{x}_t)\,\big\Vert\,\prod_{i\in G}
p(x^{(i)}\mid\mathbf{x}_t)\big) = \mathrm{TC}(G\mid\mathbf{x}_t)$, cioè un bit
per il gruppo di tre del linguaggio di parità. Ne segue la strategia usata in
pratica, che è adattiva: a ogni passo si scoprono le posizioni su cui il
modello è più sicuro (quelle a entropia più bassa), perché lì la dipendenza
residua dalle altre tende a essere minore {cite}`ghazvininejad2019mask`. È il
criterio di chi risolve un sudoku partendo dalla casella più vincolata.

Le conseguenze pratiche, in ordine di importanza, sono le seguenti:

- **Riuso della cache, solo a blocchi.** Un modello autoregressivo riusa senza
  costi aggiuntivi le rappresentazioni delle posizioni precedenti; la diffusione
  su tutta la sequenza, invece, ricalcola a ogni passo le rappresentazioni di
  tutte le posizioni. Il
  costo di un passo è quindi quello di un passaggio completo nella rete, e il
  guadagno esiste solo se i passi sono molti meno delle posizioni. Si tratta di
  un guadagno di latenza più che di calcolo: i FLOP totali crescono con il
  numero di passi, ma la decodifica autoregressiva è limitata dalla lettura dei
  pesi, e un passo su molte posizioni costa poco più di un passo su una sola.
  Le varianti a blocchi {cite}`arriola2025block` applicano la diffusione dentro
  ciascun blocco e l'autoregressione fra un blocco e il successivo, e riusano la
  cache dei blocchi già scritti; una cache approssimata si può dare anche ai
  modelli che guardano in tutte e due le direzioni {cite}`wu2025fastdllm`. I
  modelli più recenti seguono questa via, e rinunciano al parallelismo massimo
  per poter riusare la cache.
- **Verosimiglianza solo come limite.** Questi modelli forniscono un limite
  variazionale della verosimiglianza e non il suo valore esatto: quando si
  misura la loro perplessità accanto a quella dei modelli autoregressivi, si
  confronta quindi un limite con un valore esatto, e i risultati vanno letti
  tenendone conto.
- **Riempimento gratuito.** Completare un buco in mezzo a un testo, o generare
  rispettando vincoli su posizioni sparse, è il funzionamento ordinario del
  modello, e non un adattamento: si parte da uno stato in cui quelle posizioni
  sono già scritte.
- **Calcolo regolabile a piacere.** Lo stesso modello si può usare con dieci
  passi o con cento, e scegliere al momento della richiesta il compromesso fra
  qualità e latenza, senza riaddestrarlo.

`````

## Dove sta questa famiglia

`````{tab} Elementare

I modelli linguistici a diffusione esistono già, e sono stati addestrati su
larga scala. Nel 2025 LLaDA, un modello con otto miliardi di parametri, ha
ottenuto sulla maggior parte delle prove risultati paragonabili a quelli dei
modelli autoregressivi di pari dimensione, che scrivono una parola alla volta.
Nel 2026 DiffusionGemma, costruito adattando un modello autoregressivo,
riscrive blocchi di 256 token alla volta. Se e dove questi modelli restino
indietro è ancora una domanda aperta, ma il linguaggio a tre bit indica dove
guardare: la generazione di testi lunghi, in cui una parola dell'inizio può
determinare una parola della fine, e ogni passo parallelo perde una parte di
quel legame.

Al contrario, questa famiglia è già in vantaggio [nei compiti in cui il testo
va riempito invece che scritto di seguito]{.pt-matita}: completare un modulo,
correggere un pezzo di codice in mezzo a un file, generare un testo che
rispetti vincoli sparsi. In questi compiti la scrittura da sinistra a destra è
un ostacolo, e procedere come nel sudoku è il modo giusto.

Gli stessi metodi, infine, si applicano a qualunque oggetto fatto di simboli
che abbia una struttura da rispettare. Le molecole sono insiemi di atomi legati
fra loro, le proteine sono sequenze di amminoacidi, un programma è una sequenza
di simboli che segue una grammatica: in tutti questi casi riempire le posizioni
in un ordine deciso dai vincoli è più naturale che scrivere da sinistra a
destra.

`````

`````{tab} Superiore

La fattorizzazione indica anche dove cercare il divario rispetto ai modelli
autoregressivi, e ne deriva una previsione verificabile: il divario deve
concentrarsi sui compiti in cui la dipendenza fra posizioni lontane è forte,
cioè sulla generazione lunga, e ridursi dove il contesto determina quasi tutto,
cioè sulla comprensione. Al 2026 i lavori su larga scala non l'hanno ancora
messa alla prova in questa forma. LLaDA {cite}`nie2025llada`, nel 2025, ottiene
prestazioni paragonabili a quelle di un modello autoregressivo di pari
dimensione sulla maggior parte dei compiti, e un vantaggio netto dove l'ordine
da sinistra a destra è d'intralcio, come nella *reversal curse*. Nel 2026
DiffusionGemma {cite}`diffusiongemma2026` costruisce un modello a diffusione
adattando un modello autoregressivo, e raffina in parallelo blocchi di 256
token, in media una ventina di token per passaggio: segue quindi la via a
blocchi, e non la diffusione sull'intera sequenza.

Il limite deriva dalla fattorizzazione, e non dalla diffusione in sé. Un passo
parallelo esatto richiederebbe di campionare dalla distribuzione congiunta
delle posizioni da scoprire, e non si conosce un modo generale di farlo con una
sola valutazione della rete. Le tecniche che riducono il divario (la scoperta
adattiva guidata dall'entropia, la correzione delle posizioni già scritte, i
gruppi piccoli nei punti critici) agiscono tutte sull'errore di
fattorizzazione.

Il caso continuo e quello discreto obbediscono allo stesso principio, se si
guarda a come la probabilità si sposta fra gli stati: il rapporto fra
probabilità di stati vicini svolge la funzione del gradiente della log-densità,
la matrice generatrice quella della deriva, e le tre letture (variazionale, del
punteggio, del flusso) si riscrivono tutte nel caso discreto
{cite}`lai2026principles`. La stessa fonte avverte però che la traduzione non è
letterale. In uno spazio finito non esiste una geometria euclidea, quindi il
gradiente rispetto allo stato non ha un analogo diretto, e un cammino di
probabilità non determina un'unica matrice generatrice. Con questa cautela, chi
ha capito il caso continuo può leggere il discreto come una sua traduzione, e
la traduzione vale anche sul piano pratico: le tecniche di guida della
{doc}`sezione su guida e allineamento </ModelliDiffusione/guida>` hanno in
molti casi una controparte discreta (la guida senza classificatore, per
esempio, combina le due predizioni sui logit), benché non tutte si traducano
nella stessa forma.

Infine, [questa famiglia rende naturali i compiti di riempimento
vincolato]{.pt-matita}, una forma che assumono molti problemi importanti fuori
dal linguaggio: la generazione di molecole con proprietà imposte, la
progettazione di sequenze proteiche con siti fissati, la sintesi di programmi
con un'interfaccia data. In tutti questi problemi l'ordine di scrittura è un
vincolo artificiale, e rimuoverlo è un vantaggio.

`````

Resta un'ultima differenza con il caso continuo, e riguarda il processo
inverso. Anche nel caso discreto esiste una regola esatta, che dice istante per
istante con quale probabilità ogni posizione mascherata torna a essere una
parola, come nel continuo fa il risultato di Anderson della
{doc}`sezione sul limite continuo </ModelliDiffusione/sde-e-ode>`. La regola
esatta, però, scopre una posizione alla volta. Il processo in avanti cancella
infatti ogni posizione per conto suo, e due cancellazioni nello stesso identico
istante non avvengono mai.

Scoprire due posizioni insieme vuol dire quindi saltare, e il salto è
un'approssimazione {cite}`campbell2022continuous`: la stessa che si fa nel
linguaggio a tre bit riempiendo le tre posizioni in un colpo solo. Proprio
l'uso parallelo, che rende conveniente questa famiglia, è quello in cui
l'approssimazione pesa. D'altra parte il discreto ha un vantaggio: qui l'errore
si azzera dopo un numero finito di passi, uno per posizione, mentre nel
continuo si azzera soltanto con passi infinitamente piccoli.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- A una parola non si può aggiungere un pizzico di rumore, perché fra due
  simboli non c'è niente in mezzo. Il metodo che funziona è cancellarla,
  sostituendola con un segnaposto: chi ripulisce sa dove guardare, e le parole
  rimaste sono quelle vere.
- L'obiettivo di addestramento è un compito già noto: indovinare le parole
  cancellate, con una frazione di cancellazione che si sorteggia invece di
  restare fissa. Su questo compito è stata addestrata una generazione di
  modelli linguistici; la diffusione vi aggiunge una procedura per generare un
  testo da zero.
- Il vantaggio è riempire le posizioni in parallelo, invece che una parola alla
  volta, e in qualunque ordine. Il costo è preciso e si misura: scoprire più
  posizioni insieme equivale a trattarle come indipendenti, e dove non lo sono
  escono parole che violano la regola. Sul linguaggio a tre bit un passo solo
  produce metà delle parole sbagliate; due passi non ne producono nessuna. Il
  risparmio non è completo: a ogni passo si rilegge da capo la frase intera,
  quindi il metodo conviene solo se i passi sono molti meno delle parole. Per
  questo i modelli più recenti scrivono a blocchi.
- Il numero di passi necessari dipende meno dalla lunghezza del testo che da
  quanto le parti si condizionano a vicenda, e per questo in pratica si
  scoprono per prime le posizioni su cui il modello è più sicuro, come nel
  sudoku, dove si comincia dalla casella più vincolata.
- Questa famiglia ha già un vantaggio chiaro nei compiti di riempimento:
  completare un buco in mezzo a un file, rispettare vincoli su posizioni
  sparse, generare molecole o sequenze con parti fissate. Sulla scrittura di
  testi lunghi, al 2026, il confronto con i modelli autoregressivi è ancora
  aperto.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il processo in avanti è una catena di Markov sul vocabolario con matrice
  $\mathbf{Q}_t$. La variante assorbente (verso $\texttt{[MASK]}$) si è imposta
  perché lo stato dichiara dove è avvenuta la corruzione, e la posteriore si
  fattorizza sulle sole posizioni mascherate. Il nucleo è indipendente per
  posizione e ha una forma chiusa a ogni istante, quindi in addestramento
  $\mathbf{x}_t$ si estrae in un colpo solo, senza simulare la catena
  (*simulation-free*).
- Il limite variazionale si riduce a una cross-entropia sulle posizioni
  mascherate, pesata da $-\alpha_t'/(1-\alpha_t)$, che è positivo perché il
  programma di mascheramento decresce; non compaiono né il punteggio né una KL
  fra gaussiane. A meno dei pesi, è il modellamento mascherato del linguaggio
  di BERT esteso a tutte le frazioni di maschera, con in più un campionatore.
- Scoprire $k$ posizioni insieme vuol dire campionare dal prodotto delle
  marginali invece che dalla congiunta, e il campionamento è corretto solo se
  le posizioni sono condizionatamente indipendenti. La quantità che misura
  l'errore è la multi-informazione del gruppo, non le informazioni mutue a
  coppie. Sul linguaggio di parità le informazioni mutue a coppie sono tutte
  nulle, eppure un passo solo dà una frazione di parole valide pari a $0{,}499$
  e otto stati invece di quattro; due passi (prima una coppia, poi il bit
  restante) danno la distribuzione esatta. La strategia pratica è scoprire per
  prime le posizioni a entropia minima.
- Quanto ai costi, la cache si riusa solo nelle varianti a blocchi (la
  diffusione su tutta la sequenza ricalcola a ogni passo l'intera sequenza), e
  la verosimiglianza è disponibile solo come limite. Quanto ai guadagni, il
  riempimento vincolato diventa naturale, e il calcolo si regola al momento
  della richiesta senza riaddestrare il modello.
- La formulazione a tempo continuo sostituisce il gradiente della log-densità
  con il rapporto fra probabilità di stati vicini, e la deriva con la matrice
  generatrice. La struttura del caso continuo si traduce nel discreto, comprese
  molte tecniche di guida, ma non alla lettera, perché in uno spazio finito il
  gradiente rispetto allo stato non ha un analogo diretto.
```
`````

I modelli di diffusione sono partiti da una procedura per rovinare le immagini
e sono arrivati a una teoria che indica quale traiettoria seguire, con quanti
passi, in quale direzione piegarla e che cosa fare quando lo stato non è fatto
di numeri. In tutte le versioni resta uguale l'idea di partenza: invece di
chiedere a una rete di produrre in un colpo qualcosa di complicato, le si
chiede molte volte di sistemare qualcosa di poco rovinato, e si concatenano le
risposte. Su immagini e video la famiglia si è imposta; sul testo il confronto
è ancora aperto.

C'è anche una domanda a cui la diffusione risponde solo in parte: quanto è
probabile, per il modello, un dato che gli si mostra? Se ne occupa il
{doc}`capitolo sui modelli a verosimiglianza esatta
</VerosimiglianzaEsatta/overview>`.
