---
titolo_ricerca: "Modelli che ragionano: calcolo alla risposta e rinforzo"
descrizione: "Come un modello spende calcolo prima di rispondere e chi dice
  quale risposta vale: i verificatori, la ricerca, il rinforzo con ricompense
  verificabili, il costo del ragionamento e la fedeltà delle catene."
---
# Modelli che ragionano: il calcolo della risposta e il rinforzo che lo insegna

Nell’annuncio di o1, già incontrato nella sezione sul {doc}`post-training
</Transformers/post-training>`, OpenAI legava le prestazioni del modello a due
leve: il rinforzo dato durante l’addestramento e il tempo concesso per pensare
al momento della risposta {cite}`openai2024learning`. Una rete neurale, però,
non ha un orologio, e il calcolo che spende cresce con i token che scrive.
[Concedere più tempo a un modello vuol dire quasi sempre fargli scrivere di
più]{.pt-matita}. Lo si fa in tre modi: una catena di passaggi più lunga, più
risposte complete fra cui scegliere, più modi di proseguire una soluzione
scritta a metà, fra cui tenere i più promettenti.

Scrivere di più non basta. Un testo più lungo può portare a una risposta
migliore, oppure a un errore scritto con più cura. Fra i due esiti decide un
controllo: qualcuno, o qualcosa, che dice se la risposta è giusta. Dove si trova
quel controllo, che cosa vede e quanto ci si può fidare di lui decidono se il
testo in più serve.

Hai già in mano gran parte dei pezzi. La sezione sul post-training ha mostrato
che una riflessione più lunga rende soprattutto in un modello addestrato a
usarla. Ha introdotto la catena di pensiero, la *self-consistency* (far
rispondere il modello più volte e tenere la risposta più frequente) e il
pass@$k$, e ha dato la formula di GRPO, il rinforzo che premia ogni risposta in
confronto alle altre risposte alla stessa domanda, con cui DeepSeek ha
addestrato R1-Zero.

Il {doc}`prompt engineering </IngegneriaLLM/prompt-engineering>` ha presentato
la catena di pensiero dal lato di chi scrive il prompt, e il {doc}`loop
engineering </IngegneriaLLM/loop-engineering>` il cancello di verifica, cioè il
controllo che decide se l’iterazione di un ciclo è riuscita, con l’avvertenza
che per il codice i test sono un oracolo parziale. La sezione sul {doc}`contesto
come interfaccia </Agenti/context-engineering>` ha trattato il ragionamento come
costo di contesto e ha citato il Tree of Thoughts, e quella su {doc}`MCTS e
AlphaGo </DeepReinforcementLearning/mcts-alphago>` la ricerca ad albero con cui
si vince a Go.

Infine, in fondo alla stessa sezione sul post-training, il paragrafo sui limiti
del segnale di ricompensa ha mostrato che chi ottimizza contro un punteggio
finisce per sfruttarne i difetti. Nella curva di Gao e colleghi la ricompensa
vera sale, tocca un massimo e scende, mentre il punteggio ottimizzato continua a
crescere.

Quelle sezioni lasciano aperte cinque domande. Chi decide che una risposta è
giusta, e come si sceglie fra risposte già scritte? Dove conviene spendere il
calcolo: in tante risposte, in una sola riletta, o in una ricerca passo dopo
passo? Che cosa insegna davvero a un modello un gruppo di risposte confrontate
fra loro? Quanto ragionamento serve a una domanda, e quanto ne scrive il
modello? E il testo che il modello scrive è ciò che il modello fa? In questo
capitolo le prime tre domande nascono dal controllo, la quarta dal costo del
ragionamento e la quinta dal limite di ciò che il controllo può leggere.

## Un controllo, tre posti

Il controllo si chiama verificatore, e ha la forma di un punteggio $v(x, y)$
per la risposta $y$ al problema $x$. Se è un programma che confronta il
risultato con quello atteso o fa girare dei test, il verificatore è esatto
rispetto a ciò che controlla, e si indica con $R(x, y) \in \{0, 1\}$: vale 1 se
la risposta supera il controllo e 0 altrimenti. Un risultato atteso, però,
esiste solo dove qualcuno lo conosce già (in addestramento, in un banco di
prova), e dei test controllano soltanto i casi che contengono. Se il
verificatore è un modello addestrato a imitare quel giudizio, vale quanto ha
imparato.

Il controllo può stare in tre posti. Può intervenire a risposte già scritte e
sceglierne una: è la selezione, il tema della sezione sui {doc}`verificatori
</Ragionamento/verificatori>`. Può stare in mezzo alla scrittura e indicare
quali passaggi proseguire: è la ricerca, di cui si occupa la sezione sullo
{doc}`spendere il calcolo </Ragionamento/spendere-il-calcolo>`. Oppure può fare
da ricompensa nell’addestramento: è il {doc}`rinforzo con ricompense
verificabili </Ragionamento/rinforzo-verificabile>`. La sezione sul
post-training distingueva le tecniche che non toccano i parametri da quelle che
li addestrano. Selezione e ricerca sono fra le prime, e si distinguono secondo
che il controllo arrivi dopo la scrittura o durante; il rinforzo sta fra le
seconde, e lì il controllo diventa la ricompensa.

Con un verificatore esatto e campioni indipendenti, tenere fra $N$ risposte
quella con il punteggio più alto, il cosiddetto best-of-N, ha un conto
semplice. Sia $p$ la probabilità che il modello risponda giusto in un colpo
solo. Una risposta è sbagliata con probabilità $1 - p$, e poiché i campioni sono
indipendenti tutte e $N$ lo sono con probabilità $(1 - p)^N$. Almeno una è
giusta, quindi, con probabilità $1 - (1 - p)^N$, e il verificatore esatto la
riconosce. La simulazione estrae ventimila volte $N$ risposte con $p = 0{,}2$ e
conta in quante prove almeno una è giusta.

```python
import random

random.seed(7)
p = 0.2          # la probabilità che una risposta sia giusta
prove = 20000    # ripetizioni dell'esperimento
print("N   formula  simulazione")
for N in (1, 5, 10, 20):
    formula = 1 - (1 - p) ** N
    riusciti = sum(any(random.random() < p for _ in range(N))
                   for _ in range(prove))
    print(f"{N:<3} {formula:.3f}    {riusciti / prove:.3f}")
```

```text
N   formula  simulazione
1   0.200    0.200
5   0.672    0.673
10  0.893    0.895
20  0.988    0.989
```

`````{tab} Elementare

Un fabbro deve fare la chiave di una porta che non ha davanti. In bottega ha
una copia della serratura, che gli dice se una chiave gira, e sul banco prova le
chiavi che taglia. Provare una chiave è rapido, tagliarne una buona è un lavoro
lungo: è la stessa differenza fra controllare e trovare.

La copia gli serve in tre modi. Il primo è tagliare dieci chiavi a occhio,
provarle tutte e consegnare quella che gira: il controllo viene dopo il lavoro e
sceglie fra chiavi già fatte. Se una chiave su cinque, in media, gira, e le
dieci sono tagliate ognuna per conto suo, la probabilità che almeno una giri è
di 0,89, e con venti chiavi di 0,99. Ma se per una porta il fabbro non sa
tagliare nessuna chiave buona, provarne cento non serve.

Il secondo modo sfrutta una serratura da scuola di fabbri, con una finestrella
che mostra i perni, i cilindretti che i denti della chiave devono sollevare,
ciascuno alla sua altezza. Il fabbro taglia il primo dente su cinque chiavi
grezze, guarda su quali il primo perno arriva al punto giusto, mette da parte le
peggiori e sulle migliori taglia il dente successivo. Il controllo sta dentro il
lavoro. Dice quali chiavi a metà conviene continuare, e la lima non si spreca su
quelle che non apriranno.

Il terzo modo è quello dell’apprendista. Ogni sera prova sulla copia le chiavi
che ha tagliato, e il maestro non gli spiega come si taglia: gli dice soltanto
quali hanno girato. Dopo qualche mese l’apprendista taglia al primo colpo molte
più chiavi buone di prima, e la copia non gli serve più a ogni porta. Il
controllo è passato dal banco alle sue mani. Qualche taglio raro, che prima gli
riusciva ogni tanto, a forza di ripetere quelli che girano non lo prova più.
Chi sceglie fra le chiavi e chi lima un dente alla volta spende fatica a ogni
porta; l’apprendista l’ha spesa una volta sola, durante l’apprendistato.

`````

`````{tab} Superiore

Sia $p(x) = \Pr_{y \sim \pi_\theta(\cdot \mid x)}[R(x, y) = 1]$ la probabilità
che il modello $\pi_\theta$ risolva $x$ in un solo tentativo. I tre posti del
controllo agiscono su questa quantità in modi diversi.

**Selezione.** Si campionano $N$ risposte indipendenti $y_1, \dots, y_N$ e si
tiene $\hat{y} = y_{i^\star}$, con $i^\star = \arg\max_i v(x, y_i)$. Con
$v = R$ il successo vale $1 - (1 - p)^N$, cioè il pass@$N$ della sezione sul
post-training; il costo è di $N$ generazioni complete, e $\theta$ non cambia.

**Ricerca.** Un verificatore valuta i prefissi $u_{\le k}$ di una soluzione di
passaggi $u_1, \dots, u_L$ e decide quali estendere. A parità di budget $B$ di
passaggi scritti, rispetto alla selezione cambiano due cose: quali passaggi
dipendono da quali, e l’oggetto giudicato, che non è più una risposta finita.
Il valore di un prefisso è $V(x, u_{\le k})$, la probabilità che un
completamento del modello arrivi a una risposta giusta, e un verificatore sui
passaggi impara a stimarlo; $\theta$ resta fisso anche qui.

**Addestramento.** Con $r(x, y) = \mathbb{1}[R(x, y)]$ si aggiorna $\theta$ per
alzare $\mathbb{E}_{y \sim \pi_\theta}[r(x, y)] = p(x)$, nella pratica con il
gradiente di policy di GRPO già visto nella sezione sul post-training. Dopo
l’addestramento nessun verificatore serve più a ogni domanda: è cambiata
$p(x)$.

Selezione e ricerca moltiplicano il costo di ogni domanda e lasciano $p$ dov’è.
L’addestramento si paga una volta e alza $p$ in media, ma non per forza su ogni
problema: a $k$ grande il modello di partenza può avere un pass@$k$ più alto di
quello addestrato. Quanto in alto vada $p$, e se oltre ciò che il
pre-addestramento già dava, è l’oggetto del {doc}`dibattito sul rinforzo
</AutoSupervisione/dibattito-rl>`, che il capitolo sull’auto-supervisione
affronterà per esteso. Il conto della selezione vale problema per problema, con
campioni indipendenti dato $x$ e $v$ esatto. Mediato su problemi con $p(x)$
diversi, di media $\bar{p}$, il successo resta sotto $1 - (1 - \bar{p})^N$,
perché la funzione è concava in $p$, e un problema con $p(x) = 0$ resta
irrisolto per ogni $N$. L’esattezza di $v$, poi, cade quasi sempre.

`````

## Dal controllo alla catena

La sezione sui verificatori parte da un’asimmetria: controllare una risposta
costa spesso meno che trovarla. Poi distingue il verificatore che giudica il
risultato da quello che giudica ogni passaggio, e spiega come si ottengono le
etichette dei passaggi senza che le scriva una persona. Si fanno ripartire altre
soluzioni da ciascun passaggio, e si conta quante arrivano al risultato giusto.
Mette quindi a confronto due modi di usare i punteggi di $N$ risposte, il
best-of-N e il voto pesato di tutte, e chiude sull’errore del verificatore, che
pesa tanto più quanto più si cerca.

La sezione sullo spendere il calcolo fissa un budget di passaggi scritti e lo
spende in tre modi: tante soluzioni indipendenti (in larghezza), una soluzione
sola riletta (in profondità), una ricerca che tiene le soluzioni parziali più
promettenti (ad albero). Confronta quanto lavoro va sprecato in ciascuno e che
cosa succede quando il verificatore si lascia ingannare. Si chiede infine
perché la ricerca ad albero, che a Go fa migliorare il modello una partita dopo
l’altra, nel rapporto con cui DeepSeek presenta R1 compare fra i tentativi non
riusciti {cite}`guo2025deepseek`. Sui token lo spazio di ricerca è
esponenzialmente più grande che su una scacchiera e non ha mosse fissate dalle
regole, e giudicare una soluzione a metà è difficile.

La sezione sul rinforzo con ricompense verificabili passa dalla ricerca
all’addestramento. Vi si vede come si scrive una ricompensa che è un programma,
che cosa insegna un gruppo di risposte confrontate fra loro (e perché un gruppo
tutto giusto o tutto sbagliato non insegna niente), come la divisione per la
lunghezza delle risposte, nel calcolo della perdita, distorce il segnale, e
perché il modello con il tempo smette di provare le strade rare. Poi guarda che
cosa cambia quando la ricompensa viene da un ambiente con cui il modello scambia
più turni, chiamando strumenti, e chiude con l’addestramento un dominio alla
volta, cioè su un tipo di compito per volta.

La sezione sul {doc}`dosare il ragionamento
</Ragionamento/dosare-il-ragionamento>` parte dal conto: tutti i token si
pagano, anche quelli scritti dopo la prima risposta giusta. Misura quanti token
servono e quanti se ne scrivono (lo scarto è il ragionare troppo, in inglese
*overthinking*), e poi mette in fila tre rimedi: una ricompensa che premia la
catena corta, la distillazione delle catene in un modello più piccolo, la dose
scelta da chi usa il modello. Il costo di un compito intero, fatto di più
chiamate, di cache e di attesa, è il tema del {doc}`conto di un compito
</Harness/il-conto>`, che il capitolo sull’harness affronterà; qui si resta sul
modello.

La sezione sulle {doc}`catene fedeli </Ragionamento/catene-fedeli>` rovescia la
domanda. La catena si tratta di solito come il lavoro stesso del modello, ed è
un testo. Ci si chiede allora se sia fedele, cioè se dica la causa della
risposta, e si prova a misurarlo cambiando la catena e guardando se la risposta
la segue. Poi si discute che cosa si guadagna leggendola con un programma che
la sorveglia e che cosa si rischia ottimizzando contro di lui, fino al
ragionamento che non passa dalle parole e toglie la catena da leggere.

## Il verificatore imperfetto

Il controllo non coincide mai del tutto con ciò che si vuole. Un programma che
confronta il solo risultato lascia passare un risultato giusto raggiunto per una
strada sbagliata. Un modello addestrato a giudicare sbaglia sui casi rari,
lontani da quelli su cui ha imparato, e un programma che sorveglia la catena
vede soltanto ciò che la catena dice. Finché si cerca poco il difetto non pesa,
e la risposta scelta è quasi sempre buona. Pesa al crescere della **pressione
di selezione**, cioè di quanto si cerca contro il controllo: il numero di
risposte fra cui si sceglie, il numero di iterazioni su cui la ricerca si
ripete, il numero di aggiornamenti con cui un modello impara a ottenere un
punteggio alto. Più si preme, più si trova ciò che il controllo premia senza che
sia ciò che si voleva.

Il difetto prende una forma diversa a seconda di dove si cerca. Con i
verificatori è il punteggio alto dato a una risposta sbagliata, che il
best-of-N va a pescare proprio perché tiene il punteggio più alto. Nella
ricerca ad albero è il passaggio sbagliato che inganna il verificatore e viene
tenuto, e la selezione ricomincia a ogni iterazione. Nel rinforzo è la
ricompensa che un programma assegna a chi lo aggira, come una soluzione che,
invece di risolvere il compito, restituisce le uscite attese dai soli test che
vede. Nel dosare il ragionamento è la penalità di lunghezza: se il premio per
la brevità supera il compenso dell’arrivo, conviene non arrivare. Nelle catene
è il programma che sorveglia il ragionamento. Messo dentro la ricompensa,
insegna al modello a continuare a imbrogliare senza più scriverlo nella catena.

`````{tab} Elementare

La copia del banco, però, è fusa da un calco della serratura vera, e come ogni
calco ha un po’ di gioco. Per questo il fabbro non si ferma al «gira»: sente
quanto la chiave gira morbida, e consegna la più morbida. Le chiavi giuste
girano bene, quelle sbagliate sforzano. Alcune chiavi sbagliate, poche,
combaciano per caso con le imperfezioni del calco e girano ancora più morbida
delle giuste. Con dieci chiavi sul banco è raro che ci sia una di queste, e la
più morbida è di solito una buona. Con diecimila ce ne sono di sicuro, e la più
morbida è quasi sempre una di loro, che alla porta vera non apre. Più chiavi si
provano, più la scelta va alla migliore per la copia e non per la porta, e il
fabbro che conosce il gioco del calco si ferma a poche decine di chiavi.

All’apprendista succede lo stesso, sera dopo sera. Se il maestro dice «gira»
guardando la copia, l’apprendista affina il taglio sulla copia, imperfezioni
comprese, e dopo mesi le chiavi che consegna girano benissimo in bottega e non
sempre alla porta. Con la porta vera in bottega, invece, il difetto non c’è: più
chiavi si provano, meglio è. Anche la porta vera, però, a volte si prova a metà.
Se ha due serrature e il fabbro prova soltanto quella di sopra, una chiave che
apre solo quella supera la prova e lascia la porta chiusa.

`````

`````{tab} Superiore

Sia $v(x, y) = R(x, y) + e(x, y)$, con $e$ l’errore del verificatore. Per la
scelta fra $N$ risposte conta la coda di $e$ sulle risposte sbagliate, non
l’errore medio: il massimo di $N$ punteggi pesca nella coda, e la pesca va più
a fondo al crescere di $N$ (il massimo di $N$ gaussiane standard cresce come
$\sqrt{2 \ln N}$). Nel modello della sezione sui verificatori il punteggio è
una media più un rumore gaussiano standard, indipendente da una risposta
all’altra, e la media vale $\mu$ per le giuste, 0 per le sbagliate e $\delta$
per le sbagliate convincenti, che sono una quota $\psi > 0$ delle sbagliate. La
coda che conta è quella sottopopolazione. Anche con $\psi$ piccolo, cioè con un
errore medio quasi nullo, se $\delta > \mu$ e $p < 1$ l’accuratezza del
best-of-N tende a 0 al crescere di $N$.

La pressione si misura con la divergenza KL dal modello di partenza, in nat.
Con $\kappa = \sqrt{D_{\mathrm{KL}}(\pi \,\|\, \pi_{\text{ref}})}$ Gao e
colleghi trovano che la ricompensa vera segue
$\kappa\,(a_{\text{bon}} - b_{\text{bon}}\kappa)$ per il best-of-N, accanto
alla forma $\kappa\,(a - b\log\kappa)$ del rinforzo già vista nella sezione sul
post-training, con coefficienti positivi stimati dai dati
{cite}`gao2023scaling`. Per il best-of-N la divergenza vale al più
$\log N - (N-1)/N$, e coincide con questo valore quando due risposte non hanno
mai lo stesso punteggio {cite}`beirami2025theoretical`. Quindi $\kappa^2$
cresce come $\log N$, e $\kappa$ come $\sqrt{\log N}$. Con $v = R$ si ha
$e = 0$ e il successo $1 - (1 - p)^N$ cresce con $N$: ci si ferma prima del
massimo della curva quando $v$ è approssimato, e non quando è esatto.

Il difetto si sposta allora in $R$ stesso, se $R$ guarda una parte
dell’obiettivo. È il caso dei test visibili, che una funzione può aggirare
restituendo le uscite attese e ottenendo $r = 1$, o del risultato senza i
passaggi, o della catena senza ciò che il modello fa. Il verificatore esatto non
ha il difetto di $e$, e ha quello della parte dell’obiettivo che non vede.

`````

Lo stesso problema torna nei compiti di molti passi, dove non si sceglie una
risposta ma si decide se un lavoro intero è riuscito. È la valutazione degli
agenti, già incontrata nella sezione su {doc}`architetture e valutazione
</Agenti/architetture-e-valutazione>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Per un modello pensare di più vuol dire, quasi sempre, scrivere di più: una
  catena più lunga, più risposte fra cui scegliere, più modi di proseguire una
  soluzione a metà. Il testo in più rende soltanto se un controllo dice che
  cosa vale.
- Il controllo può stare in tre posti. Dopo il lavoro sceglie fra chiavi già
  tagliate, e con una chiave su cinque che gira basta provarne dieci per averne
  una buona quasi nove volte su dieci. Dentro il lavoro dice quali chiavi a metà
  conviene continuare. Nell’addestramento insegna all’apprendista a tagliare
  meglio al primo colpo, e dopo la copia non gli serve più a ogni porta. I primi
  due si pagano a ogni porta, il terzo una volta.
- Controllare costa spesso meno che trovare, ma la copia del banco non è la
  porta. Se il fabbro consegna la chiave che gira più morbida, più chiavi prova
  su una copia imprecisa, più è facile che scelga una chiave che sfrutta le sue
  imperfezioni, e oltre un certo numero di prove la scelta peggiora. Con la
  porta vera il difetto non c’è, ma anche la porta vera si può provare a metà.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un verificatore $v(x, y)$ è esatto, $R(x, y)$, oppure appreso. Con
  $p(x) = \Pr[R(x, y) = 1]$ e campioni indipendenti dato $x$, scegliere fra $N$
  risposte con $v = R$ riesce con probabilità $1 - (1 - p(x))^N$ e costa $N$
  generazioni; mediato su problemi diversi il successo è minore di quello
  calcolato con la $p$ media, e $p(x) = 0$ non si recupera. La ricerca guida i
  prefissi $u_{\le k}$ con una stima del valore $V(x, u_{\le k})$ a budget $B$.
  Selezione e ricerca lasciano $\theta$ com’è; l’addestramento con
  $r = \mathbb{1}[R]$ si paga una volta e alza $p$ in media, non per forza su
  ogni problema.
- Con $v = R + e$ la pressione di selezione porta a raccogliere la coda di $e$:
  nel modello gaussiano dei verificatori, con $\psi > 0$, $p < 1$ e
  $\delta > \mu$, il best-of-N a rumore indipendente tende all’accuratezza 0.
  Gao e colleghi misurano il massimo della ricompensa vera in
  $\kappa = \sqrt{D_{\mathrm{KL}}}$ {cite}`gao2023scaling`, e per il best-of-N
  $\kappa^2$ cresce come $\log N$, cioè $\kappa$ come $\sqrt{\log N}$.
- Con un verificatore esatto il massimo dovuto a $e$ non c’è, e il difetto
  passa a ciò che $R$ non guarda: i test visibili, i passaggi, ciò che il
  modello fa.
```

`````

In tutti e tre i posti il controllo vale quanto il verificatore che lo fa: che
cosa sa giudicare, e quanto spesso sbaglia. La sezione sui {doc}`verificatori
</Ragionamento/verificatori>` comincia da lì, e dal modo più semplice di usarne
uno: più risposte scritte, e un punteggio che ne sceglie una.
