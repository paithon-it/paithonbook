---
titolo_ricerca: "Reward hacking ed esplorazione con ricompense rade"
descrizione: "Perché le ricompense rade bloccano l'esplorazione e come si
  aggira: bonus di novità, curiosità intrinseca, reward shaping e il reward
  hacking."
---
# Esplorazione e ricompensa: curiosità, ricompense rade, reward hacking

Fra i 49 giochi Atari su cui nel 2015 il DQN fu messo a confronto con il
collaudatore umano, ce n'era uno in cui ottenne un punteggio desolante: zero
{cite}`mnih2015human`.

Il gioco è *Montezuma's Revenge*, un platform del 1984. Il protagonista è un
esploratore in un tempio azteco, che prima di ottenere il suo primo punto deve
scendere una scala, saltare una fune, evitare un teschio che rotola e
raccogliere una chiave. Servono decine di azioni precise, nell'ordine giusto,
per ricevere un solo segnale positivo. Un agente che sceglie le azioni a caso
quasi certamente non arriva in fondo a questa sequenza: cade, muore, e non
incontra mai una ricompensa da cui imparare.

Il DQN interpretava lo schermo senza difficoltà ed eseguiva gli stessi calcoli
che negli altri quarantotto giochi. Il problema era un altro: in quel gioco le
ricompense sono **rade** (*sparse*), cioè arrivano di rado e fra l'una e
l'altra non succede nulla, e l'agente non sa dove cercarle. È questo il
problema dell'esplorazione.

## Il problema delle ricompense rade

Nella maggior parte dei giochi Atari succede qualcosa di buono o di cattivo a
ogni secondo, e l'agente riceve così un flusso continuo di segnali con cui
correggersi. Quando invece la ricompensa arriva solo dopo una lunga sequenza di
azioni giuste (la chiave, la porta, il livello), trovarla è come cercare un ago
in un pagliaio: [finché l'agente non incontra *per caso* quella prima
ricompensa, nessun segnale gli indica in quale direzione andare]{.pt-matita}.

La probabilità di arrivarci per caso si calcola a mente: se a ogni passo le
azioni possibili sono otto e una sola è quella giusta, la probabilità di
indovinarne dieci di seguito è $8^{-10}$, cioè una su un miliardo abbondante.

Nel {doc}`capitolo sul reinforcement learning </ReinforcementLearning/overview>`
abbiamo introdotto il dilemma esplorazione-sfruttamento e la strategia
$\varepsilon$-greedy («golosa»), che con una piccola probabilità $\varepsilon$
sceglie un'azione a caso e negli altri casi prende l'azione di valore più alto.
In un ambiente come Montezuma, però, questa strategia non basta, e servono
metodi di esplorazione diversi.

## Perché $\varepsilon$-greedy non basta

`````{tab} Elementare

Stai esplorando una città enorme, e scegli la strada in questo modo: quasi
sempre imbocchi quella che ti sembra migliore, e circa una volta ogni venti
incroci tiri un dado e vai nella direzione che indica. Così passerai ore ad
andare avanti e indietro nello stesso quartiere, perché il dado non ha memoria:
non sa quali strade hai già percorso e quali no. Per raggiungere un vicolo che
si trova a dieci svolte precise da te, dovresti essere fortunato due volte a
ogni incrocio, per dieci incroci di fila: che a quell'incrocio ti venga in
mente di tirare il dado, e che il dado indichi la svolta giusta. [La
probabilità di indovinarle tutte è minuscola, e diminuisce a ogni svolta che si
aggiunge al percorso]{.pt-matita}.

Tirare il dado, quindi, ti fa girare a caso nei dintorni del punto in cui sei
già. Ti servirebbe piuttosto un'esplorazione diretta, cioè una spinta verso i
posti che non hai *ancora* visto, invece di altri giri a caso fra quelli di
sempre.

`````

`````{tab} Superiore

Con $\varepsilon$-greedy le azioni esplorative sono scelte in modo *uniforme e
indipendente* dallo stato, per cui la perturbazione è locale e non è correlata
nel tempo. Ne segue che, per raggiungere uno stato obiettivo distante $n$
azioni "insolite" dalla regione già visitata, [la probabilità di percorrere
l'intera sequenza per puro caso scala come $(\varepsilon/|\mathcal{A}|)^{\,n}$ e
decade esponenzialmente in $n$]{.pt-matita}. Un'esplorazione di questo tipo si
chiama **dithering**: è rumore attorno alla policy corrente, e non una ricerca
strutturata.

L'esplorazione *diretta*, invece, tiene conto di ciò che l'agente ha già visto
e orienta deliberatamente il suo comportamento verso le regioni poco note dello
spazio degli stati. Quando l'orientamento si estende su più passi, l'agente
accetta azioni che nell'immediato non sono né premiate né istruttive, pur di
raggiungere gli stati in cui c'è da imparare: si parla allora di *deep
exploration*, che Osband e colleghi chiamano anche *planning to learn*,
pianificare per imparare {cite}`osband2016deep`. Il modo più naturale di
ottenerla lascia invariata la regola di scelta e modifica la ricompensa che
l'agente riceve: alla ricompensa dell'ambiente si aggiunge un bonus che premia
la novità.

`````

## Bonus di novità: premiare ciò che si visita di rado

L'idea più intuitiva è anche la più antica, e risale ai tempi in cui i valori
stimati dall'agente stavano in una tabella {cite}`sutton2018reinforcement`. Se
l'agente si è trovato poche volte in un certo stato, di quello stato sa poco, e
gli conviene quindi tornarci. Basta contare quante volte lo ha visitato e
aggiungere alla ricompensa un **bonus di novità**, che diminuisce al crescere
delle visite.

`````{tab} Elementare

È il principio del turista curioso. Il tuo viaggio ha già le sue soddisfazioni
vere (il museo che volevi vedere, una buona cena), e tu ci aggiungi un piccolo
premio, che ti dai da solo, ogni volta che metti piede in un posto in cui non
eri mai stato. Il premio si riduce man mano che quel posto ti diventa
familiare: il primo giorno un quartiere ti dà il premio pieno, dopo cento
passaggi quasi niente. In questo modo sei spinto verso ciò che non conosci,
senza bisogno di tirare il dado.

Quanto valga quel premio rispetto a una buona cena lo decidi tu, e la scelta è
delicata. Se lo fissi troppo alto, girerai a vuoto per vicoli senza interesse;
se lo fissi troppo basso, non ti allontanerai dall'isolato dell'albergo.

C'è poi un errore che rende inutile il premio senza che te ne accorga: prendere
appunti troppo precisi. Se sul taccuino annoti la tua posizione al centimetro,
non ti troverai mai due volte nello stesso punto. Allora ogni passo è nuovo e
riceve il premio pieno, e un premio che vale lo stesso dappertutto non
indica più nessuna direzione.

`````

`````{tab} Superiore

Alla ricompensa dell'ambiente $r_t$ si sostituisce la ricompensa aumentata

$$
r_t^{+} = r_t + \frac{\beta}{\sqrt{N(s_t)}} ,
$$

dove $N(s_t)$ è il numero di visite allo stato $s_t$ e $\beta>0$ fissa il peso
della curiosità. Il bonus è alto sugli stati rari e tende a zero su quelli
visitati spesso, per cui l'agente è incentivato a raggiungere le regioni poco
esplorate. In particolare, sullo stato mai visitato, con $N=0$, la formula così
scritta diverge, e in teoria l'effetto è voluto: uno stato mai visto va
visitato in ogni caso. In un programma quel valore infinito va evitato,
e si scrive $\beta/\sqrt{N(s_t)+1}$, che è la forma implementata nel codice.

Il metodo mostra il suo limite negli spazi grandi o continui. Con osservazioni
ad alta dimensione, come i pixel di uno schermo, ogni stato è letteralmente
unico e $N(s_t)$ vale sempre $1$, per cui il conteggio esatto non ha senso. La
soluzione sono gli **pseudo-conteggi** (*pseudo-counts*): si stima una densità
$\rho(s)$ sugli stati visitati, e se ne ricava un conteggio *effettivo*
$\hat N(s)$ coerente con quanto la densità è "sorpresa" di rivedere $s$. Più
precisamente, sia $\rho(s)$ la probabilità che il modello di densità assegna a
$s$, e sia $\rho'(s)$ quella che gli assegnerebbe dopo averlo osservato una
volta in più (la *probabilità di ricodifica*). Lo pseudo-conteggio è il valore
che fa corrispondere lo spostamento da $\rho$ a $\rho'$ a un'osservazione in
più:

$$
\hat N(s) = \frac{\rho(s)\,\big(1-\rho'(s)\big)}{\rho'(s)-\rho(s)} .
$$

È l'approccio *count-based* esteso agli spazi grandi
{cite}`bellemare2016unifying`, che nel 2016 ottenne i primi progressi
sostanziali su Montezuma's Revenge. La radice quadrata nel bonus non è una
scelta arbitraria. Per il Teorema 1 di quel lavoro, il guadagno d'informazione
che un'osservazione porta a una mistura di modelli di densità
*learning-positive* (nessuno dei quali abbassa la probabilità di $s$ dopo
averlo osservato) è maggiorato da $\hat N(s)^{-1}$. Il teorema suggerisce
quindi che un bonus proporzionale a $\hat N(s)^{-1/2}$, come quello del MBIE-EB
di Strehl e Littman {cite}`strehl2008analysis`, induca un comportamento almeno
altrettanto esplorativo di un bonus basato su quel guadagno. Un bonus
proporzionale al guadagno stesso, invece, non supera $\hat N(s)^{-1}$ ed esplora
troppo poco per garantire un comportamento quasi ottimo; la conclusione si
ricava, nel caso tabellare, combinando quel teorema con un risultato di Kolter e
Ng.

`````

Quando gli stati sono pochi e distinti, il bonus di novità si calcola
facilmente. Ad esempio, fra sei stati visitati un numero di volte molto
diverso, il bonus va quasi tutto ai più rari:

```python
import numpy as np

# Conteggi di visita di 6 stati in un piccolo ambiente tabellare
visite = np.array([120, 40, 5, 0, 200, 1])

# Bonus di novità count-based: più raro lo stato, più alto il bonus.
beta = 0.5
bonus = beta / np.sqrt(visite + 1)   # +1 evita la divisione per zero

for s, (n, b) in enumerate(zip(visite, bonus)):
    print(f"stato {s}: visite={n:3d}  bonus={b:.3f}")
```

I due casi estremi si possono verificare a mano. Il numeratore è $0{,}5$, il
valore di `beta` scelto nel codice, e il denominatore è la radice quadrata del
numero di visite allo stato, aumentato di uno. Lo stato mai visitato riceve
quindi $0{,}5$ diviso $1$, cioè il bonus massimo, $0{,}500$. Lo stato visitato
duecento volte riceve $0{,}5$ diviso la radice di $201$, che vale poco
più di quattordici: il risultato è $0{,}035$, un bonus quattordici volte più
piccolo.

Il bonus diminuisce rapidamente all'inizio e poi sempre più lentamente. Fra
zero e tre visite si dimezza, da $0{,}500$ a $0{,}250$, e la differenza è
sensibile; fra cento e centotré visite scende da $0{,}0498$ a $0{,}0490$, cioè
quasi per nulla. L'andamento è ragionevole, perché la centesima visita a uno
stato insegna molto meno della prima.

Si noti che la regola di scelta dell'agente è rimasta quella di sempre:
prendere l'azione di valore più alto. È cambiato soltanto il valore, che ora
contiene un termine in più, e così [l'agente si dirige verso gli stati nuovi
convinto di dirigersi verso la ricompensa]{.pt-matita}.

Quando gli stati sono troppi per essere contati, il conteggio si stima: si
valuta quanto una schermata somigli a quelle già viste, e da questa somiglianza
si ricava lo *pseudo-conteggio*, che si usa al posto del conteggio vero.

## Curiosità intrinseca: la sorpresa come ricompensa

Stimare un conteggio, però, è un'operazione delicata. Un'idea più elegante
cambia la domanda: invece di chiedersi *quante volte* l'agente ha visto uno
stato, ci si chiede *quanto lo sorprende*. Se l'agente non sa prevedere che
cosa succederà, non ha ancora capito come funziona quella parte del mondo, e lì
c'è qualcosa da imparare. La sorpresa diventa così una ricompensa che l'agente
si dà da sé, e che si somma a quella del gioco. È lo stesso genere di
ricompensa intrinseca su cui si basava il livello basso dell'h-DQN, nella
{doc}`sezione sulla gerarchia <gerarchia>`: là premiava il raggiungimento di un
obiettivo assegnato, qui premia la sorpresa.

Di questa idea esistono due realizzazioni classiche, che differiscono nel modo
di misurare la sorpresa. La prima si chiama **ICM** (*Intrinsic Curiosity
Module*, modulo di curiosità intrinseca): l'agente costruisce una previsione di
«che cosa succederà se faccio questo», e riceve una ricompensa ogni volta che
la previsione è sbagliata.

La seconda si chiama **RND** (*Random Network Distillation*). Una rete
*target*, con pesi casuali e fissi, associa a ogni schermata un vettore, sempre
lo stesso per la stessa schermata; un'altra rete, il *predictor*, impara a
riprodurre quel vettore sulle schermate che l'agente visita. L'errore del
predictor è basso dove l'agente è passato spesso e alto sulle schermate nuove,
e quell'errore è la ricompensa intrinseca.

`````{tab} Elementare

Un bambino che gioca non riceve punti da nessuno, eppure esplora senza
stancarsi, attratto da ciò che non riesce a prevedere. Spinge un bicchiere
oltre il bordo del tavolo perché non sa ancora che cosa succederà; quando ha
imparato che il bicchiere cade e si rompe, quel gesto smette di interessarlo, e
ne cerca un altro. La **curiosità** è questo: un premio che ci si dà da
soli quando si è sorpresi. Allo stesso modo l'agente si costruisce un modello
di «che cosa succederà se faccio questo»; quando il modello sbaglia la
previsione, l'errore vale come una piccola ricompensa, e spinge l'agente verso
l'azione che lo ha sorpreso. Il premio si esaurisce da sé: a forza di ripetere
quel gesto, il suo esito diventa prevedibile, la sorpresa finisce e l'agente si
sposta altrove.

Applicata alla lettera, però, questa regola ha un difetto evidente. Quando
piove, le gocce sul vetro della finestra scendono ogni volta in modo diverso:
nessuno riesce a prevederle, e la sorpresa non si esaurisce mai. Un bambino
premiato soltanto dallo stupore resterebbe davanti alla finestra per sempre, a
guardare uno spettacolo che non gli insegna nulla, perché sulle gocce la sua
mano non ha alcun effetto.

Il rimedio è cambiare l'oggetto della previsione. Invece di tutto ciò che vede,
il bambino prova a prevedere soltanto la parte della scena che lo riguarda:
quella che la sua mano può cambiare, e quella che può cambiare il suo gioco (il
gatto che salta sul tavolo). Per separare questa parte dal resto, il bambino
risolve un indovinello: guarda la scena prima e la scena dopo, e prova a capire
che cosa ha fatto nel frattempo. Il bicchiere spostato di venti centimetri
aiuta a rispondere; la pioggia dietro il vetro no, perché non dipende da ciò
che lui fa. Si conserva ciò che serve a risolvere l'indovinello e si scarta il
resto: è questo il filtro che tiene il bambino lontano dalla finestra.

C'è anche un altro modo di misurare la sorpresa, che a prima vista sembra un
gioco di prestigio. Si prendono due reti costruite allo stesso modo. La prima
ha i numeri interni estratti a caso, che poi non si toccano più, e a ogni
schermata risponde con un numero privo di significato, ma sempre lo stesso per
la stessa schermata. La seconda si allena a indovinare quel numero sulle
schermate che l'agente incontra. Dove l'agente è passato spesso, la seconda
rete ha avuto il tempo di imparare e sbaglia poco; su una schermata molto
diversa da quelle già viste sbaglia parecchio, e il suo errore è il premio per
la novità.

`````

`````{tab} Superiore

Nel modulo di curiosità intrinseca ICM (*Intrinsic Curiosity Module*, Pathak e
colleghi, 2017 {cite}`pathak2017curiosity`) la ricompensa intrinseca è
l’**errore di predizione** di un modello della dinamica. L'aspetto decisivo è
che la previsione non avviene sui pixel grezzi, ma in uno spazio di feature
$\phi(s)$ appreso. Il lavoro distingue tre specie di fattori che possono
cambiare l'osservazione: quelli che l'agente controlla, quelli che non
controlla ma che lo influenzano (un veicolo guidato da un altro), e quelli che
non controlla e che non lo toccano (le foglie mosse dal vento). Uno spazio di
feature adatto conserva le prime due specie e ignora la terza.

Questa proprietà si ottiene addestrando $\phi$ con un modello di dinamica
inversa, cioè una rete che da $\phi(s_t)$ e $\phi(s_{t+1})$ stima l'azione
$a_t$ che ha portato dall'uno all'altro. In questo modo $\phi$ non ha ragione
di conservare ciò che non influenza le azioni dell'agente e non ne è
influenzato: una foglia mossa dal vento non aiuta a indovinare quale tasto è
stato premuto, e quindi esce dalla rappresentazione. Su questo spazio un
modello *forward* prevede la feature del prossimo stato, $\hat\phi(s_{t+1})$, a
partire da $\phi(s_t)$ e dall'azione $a_t$, e la ricompensa intrinseca è

$$
r_t^{\text{int}} = \frac{\eta}{2}\,\big\lVert \hat\phi(s_{t+1}) -
\phi(s_{t+1}) \big\rVert^2 ,
$$

cioè l'errore di predizione, dove $\eta>0$ è un fattore di scala. La ricompensa
è alta sugli stati di cui il modello non ha ancora imparato la dinamica, e
diminuisce man mano che il modello migliora: la curiosità si esaurisce da sé.

Una variante più semplice è RND (*Random Network Distillation*, Burda e
colleghi, 2019 {cite}`burda2019exploration`). Si fissa una rete *target* $f$
con pesi casuali e mai addestrati, e si allena una rete *predictor* $\hat f$ a
imitarne l'output sugli stati visitati. La ricompensa intrinseca al passo $t$ è
il quadrato della distanza fra le uscite delle due reti sullo stato appena
raggiunto:

$$
r_t^{\text{int}} = \big\lVert \hat f(s_{t+1}) - f(s_{t+1}) \big\rVert^2 .
$$

RND fu, per quanto risulta ai suoi autori, il primo metodo a superare la
prestazione media umana su Montezuma's Revenge senza ricorrere a dimostrazioni
umane né allo stato interno dell'emulatore; gli pseudo-conteggi, tre anni
prima, si erano già staccati dallo zero del DQN. L'articolo di RND, però, è
prudente sul risultato: l'agente
«occasionalmente completa il primo livello», e il gioco prosegue oltre quel
livello. Superare il punteggio umano medio e risolvere un gioco sono quindi due
affermazioni diverse, da tenere separate.

Il gioco è stato poi risolto da un'idea diversa, Go-Explore
{cite}`ecoffet2021first`: l'agente ricorda gli stati promettenti, *ci torna* e
solo da lì esplora, invece di affidarsi a un bonus per ritrovare la strada.
Nella versione principale vi torna ripristinando lo stato salvato
dell'emulatore, cioè proprio l'accesso a cui RND rinunciava, e ricava la policy
finale dalle traiettorie migliori, usate come dimostrazioni. Senza alcuna
conoscenza del gioco, Go-Explore quadruplica il miglior punteggio precedente;
con poche informazioni date a mano (la stanza, la posizione, il livello, le
chiavi) risolve il gioco per intero, arrivando in fondo al terzo livello. Una
variante che torna agli stati promettenti con una policy condizionata
all'obiettivo, senza ripristinare nulla, resta comunque sopra la prestazione
umana.

La differenza fra ICM e RND sta in ciò che ciascuno predice. L'errore di una
previsione può avere più cause, e due contano qui: la scarsità di dati attorno
a uno stato, che è la novità da premiare, e la casualità dell'ambiente, che
nessun addestramento riduce. ICM predice le feature dello stato successivo,
apprese in modo da conservare ciò che le azioni dell'agente influenzano o da
cui sono influenzate. Di conseguenza
filtra il rumore che non riguarda l'agente, ma resta esposto a quello che
l'agente controlla: ad esempio, un televisore con il telecomando, in cui ogni
cambio di canale produce un'immagine imprevedibile, tiene l'agente fermo
davanti allo schermo.

RND, invece, predice $f(s_{t+1})$ osservando lo stesso $s_{t+1}$. Il bersaglio
è quindi una funzione deterministica di ciò che il predictor riceve in
ingresso: la casualità della transizione non vi entra, e il rumore visto spesso
diventa familiare come qualunque altro stato. In pratica RND richiede che le
osservazioni e la ricompensa intrinseca siano normalizzate. Usa inoltre due
teste di valore, una per ciascuna ricompensa, perché il ritorno intrinseco,
a differenza di quello estrinseco, non si interrompe a fine episodio.

`````

Il nucleo di RND si scrive in poche righe di PyTorch, e con qualche riga in più
si vede che cosa misura il suo errore:

```python
import torch
import torch.nn as nn

torch.manual_seed(0)    # le reti e gli stati sotto sono sorteggiati

# RND: due reti con la stessa architettura.
# target: pesi casuali FISSI, mai addestrati; predictor: impara a imitarla.
def crea_rete(dim_stato, dim_feature=64):
    return nn.Sequential(
        nn.Linear(dim_stato, 128), nn.ReLU(),
        nn.Linear(128, dim_feature),
    )

target = crea_rete(dim_stato=16)
predictor = crea_rete(dim_stato=16)

# La rete target è congelata: non le passa mai gradiente.
for p in target.parameters():
    p.requires_grad_(False)

optimizer = torch.optim.Adam(predictor.parameters(), lr=1e-3)

def ricompensa_intrinseca(stati):
    with torch.no_grad():
        obiettivo = target(stati)            # output della rete casuale fissa
    previsione = predictor(stati)
    # errore per ogni stato = novità: alto sugli stati poco visti.
    # (media invece di somma: cambia solo la scala, e la scala si ritara a parte)
    return (previsione - obiettivo).pow(2).mean(dim=1)

stati = torch.randn(8, 16)
r_int = ricompensa_intrinseca(stati)         # bonus di novità del batch
# Il predictor si allena a ridurre l'errore sugli stati che l'agente visita:
# così quegli stati, in futuro, saranno meno "sorprendenti".
loss = r_int.mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()

# Che cosa misura davvero l'errore: tre gruppi di stati.
visti = torch.randn(64, 16)         # gli stati su cui il predictor si allena
nuovi = torch.randn(64, 16)         # mai visti, ma dalla stessa distribuzione
lontani = torch.randn(64, 16) + 3   # mai visti, e fuori dal mucchio dei visti

def errore(x):
    with torch.no_grad():
        return ricompensa_intrinseca(x).mean().item()

def stampa(quando):
    print(f"{quando}: visti {errore(visti):.3f}  nuovi {errore(nuovi):.3f}"
          f"  lontani {errore(lontani):.3f}")

stampa("prima")
for _ in range(500):                # il predictor si allena sui soli visti
    loss = ricompensa_intrinseca(visti).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
stampa("dopo ")
```

```text
prima: visti 0.108  nuovi 0.112  lontani 1.213
dopo : visti 0.000  nuovi 0.019  lontani 0.215
```

Prima dell'addestramento gli stati visti e quelli nuovi danno errori
equivalenti, perché vengono dalla stessa distribuzione. Dopo l'addestramento
l'errore è sparito sugli stati visti, è sceso quasi altrettanto sugli stati
nuovi, e sugli stati lontani resta una decina di volte più alto che sui nuovi.
Il predictor, dunque, generalizza: [RND non premia il fatto che uno stato non
sia mai stato visto, ma la sua distanza da ciò che è già stato
visto]{.pt-matita}. Uno stato nuovo ma simile a tanti altri vale poco, mentre
uno stato lontano da quelli visti vale molto, e serve all'agente per uscire
dalla regione già esplorata.

## Un modo diverso di guardare la curiosità

Nel bonus di novità come in ICM e in RND la curiosità è un premio aggiuntivo: la
ricompensa dell'ambiente non bastava, e le si è affiancata un'altra ricompensa,
costruita apposta e con un peso da tarare ($\beta$ per il bonus di novità,
$\eta$ per ICM). Si tratta di un rimedio applicato dall'esterno, anche se
da qui sono venuti i primi passi avanti su Montezuma.

Esiste una lettura opposta, in cui sapere e ottenere non sono due obiettivi
separati, e che è istruttiva anche per chi non intende adottarla. In questa
lettura l'agente non massimizza una ricompensa, ma sceglie le azioni con
un criterio unico, che tiene insieme quanto un'azione lo avvicina a ciò che
preferisce e quanto gli farebbe imparare. Il quadro si chiama **inferenza
attiva** e viene dalle neuroscienze teoriche, dove descrive la percezione e
l'azione come un unico problema {cite}`parr2022active`. La quantità che
l'agente minimizza si chiama energia libera attesa, un nome preso in prestito
dalla fisica, e contiene le due componenti insieme.
Al quadro è dedicata una {doc}`sezione del capitolo sui world model
</WorldModels/inferenza-attiva>`, e il capitolo sull'auto-supervisione se ne
serve nel {doc}`dibattito sul rinforzo </AutoSupervisione/dibattito-rl>` per
rispondere a un'obiezione. Qui interessa soltanto la luce che getta sui bonus
di novità e sulla curiosità intrinseca.

`````{tab} Elementare

Al ristorante scegli il piatto con un solo criterio, in cui contano insieme
quanto ti piacerà e quanto scoprirai assaggiandolo. Il valore di sapere,
allora, non arriva dopo come premio aggiunto: sta fin dall'inizio accanto al
valore di ottenere. Ordinare un piatto che non hai mai preso non è un
supplemento di curiosità da giustificare, perché scoprire com'è faceva parte di
ciò che cercavi, come mangiare bene. Non c'è quindi da stabilire a mano quanto
valga il curiosare rispetto al mangiare bene: tutti e due sono parti della
stessa quantità. Quanto curiosare, però, dipende ancora da quanto è forte la
voglia di un buon piatto.

[Visti in questo modo, i bonus di novità non aggiungono la curiosità a un
agente che non ce l'aveva]{.pt-matita}: la reintroducono, perché una
ricompensa che dice soltanto «quanto ti è andata bene», e mai «quanto hai
imparato», costringe a rimettere dentro la curiosità a mano. Anche il peso del
bonus, che va tarato, nasce da quella scelta iniziale.

La questione riguarda da vicino le ricompense rade. Quando per centinaia di
passi non succede niente, il «quanto mi conviene» vale zero per tutte le azioni
e non permette più di distinguerle: l'unico criterio che le mette ancora in
ordine è il «quanto ci imparo». Dentro il tempio azteco, quindi, a guidare
l'agente resta soltanto la curiosità, cioè la parte che, con le
ricompense ordinarie, va aggiunta dall'esterno.

Da questa lettura, però, non nasce un metodo migliore: nessuno dei passi avanti
ottenuti in quel tempio è arrivato per questa strada. La lettura serve a capire
da dove viene il rimedio, non a sostituirlo. Inoltre, l'affermazione che a
guidare resta soltanto la curiosità discende da come la quantità è costruita, e
non da una misura fatta su un agente reale.

`````

`````{tab} Superiore

Sul piano formale il legame è più stretto di un'analogia. Gli autori
dell'inferenza attiva mostrano che diversi schemi noti si ritrovano eliminando
alcuni termini dall'energia libera attesa. In particolare, se si annullano le
preferenze dell'agente, l'energia libera attesa cambiata di segno «è variamente
nota come sorpresa bayesiana attesa (nel contesto dell'esplorazione attentiva)
o motivazione intrinseca (nel contesto dell'apprendimento autonomo)»
{cite}`parr2022active`, che è esattamente la famiglia dei bonus di novità e
della curiosità intrinseca. I segni sono opposti: questa grandezza si
massimizza, come un bonus di novità, mentre l'energia libera attesa da cui
proviene si minimizza.

Le due letture, quindi, non sono in concorrenza: [la ricompensa intrinseca è
il caso particolare che si ottiene spegnendo il termine pragmatico]{.pt-matita},
quello legato alle preferenze dell'agente. Il legame riguarda da vicino le
ricompense rade. In un ambiente di questo tipo, per gran parte della
traiettoria il termine pragmatico assume lo stesso valore per tutte le azioni e
smette di ordinarle, per cui a decidere resta il termine epistemico, cioè la
curiosità. Si tratta di una conseguenza della decomposizione e non di una
misura: chi volesse usarla come un risultato sperimentale dovrebbe prima
verificarla.

Per chi implementa resta una differenza fondamentale: questo quadro nasce come
teoria del comportamento biologico, e nessuno dei progressi su *Montezuma's
Revenge*, dagli pseudo-conteggi a Go-Explore, deriva dall'inferenza attiva.
Serve quindi a chiarire l'origine teorica del bonus euristico, non a
sostituirlo.

`````

## Reward shaping e funzioni potenziale

Una ricompensa rada si può anche rendere più densa in modo diretto, aggiungendo
premi intermedi che guidano l'agente passo dopo passo verso l'obiettivo: è il
**reward shaping**, alla lettera «modellare la ricompensa». Un premio
intermedio aggiunto senza criterio, però, può cambiare la strategia migliore, e
il modo sicuro di aggiungerlo passa per una *funzione potenziale*, cioè un
numero associato a ogni stato.

`````{tab} Elementare

Vuoi insegnare al robot a uscire dal labirinto e, per aiutarlo, gli dai un
premietto ogni volta che si avvicina all'uscita: sembra una scelta ragionevole.
Il robot trova la porta, fa mezzo passo avanti e prende il premietto, fa mezzo
passo indietro, torna avanti e lo prende di nuovo, e passa la giornata a
dondolare sulla soglia. Ha imparato a prendersi il premietto, e dell'uscita non
gli importa più: senza accorgertene, hai cambiato tu il gioco che gli avevi
proposto.

Andrew Ng e colleghi, nel 1999, hanno trovato il modo di dare questi aiuti
senza che dondolare possa mai convenire. Assegni a ogni stanza un numero, la
sua **quota**, e a ogni passo dai al robot, come premietto, il dislivello: la
quota della stanza in cui arriva meno la quota della stanza da cui viene. Se va
dalla quota $3$ alla $5$ riceve $+2$; se poi torna sui suoi passi riceve $-2$.
Sulla soglia può dondolare quanto vuole, perché l'andata e il ritorno sommati
fanno zero.

Per assegnare quei numeri sembra che tu debba già sapere quanto dista ogni
stanza dall'uscita, e in quel caso il labirinto lo avresti risolto tu al posto
del robot. Le quote, invece, non devono essere esatte. Puoi misurarle in linea
d'aria sulla pianta, ignorando i muri, e allora una stanza vicina all'uscita ma
chiusa da un muro riceve comunque una quota alta, e lì il robot va a sbattere.
Con quote sensate il robot impara molto più in fretta, perché a ogni passo
riceve un segnale invece di procedere al buio; con quote pessime impiega più
tempo. In nessuno dei due casi impara a fare la cosa sbagliata: [la
strada migliore per uscire resta quella di prima, con le quote o
senza]{.pt-matita}.

Sulla soglia l'andata e il ritorno danno esattamente zero finché un premietto
ricevuto fra dieci passi vale quanto uno ricevuto adesso. Di solito, però, vale
meno: come nel corridoio della {doc}`sezione su Dyna <model-based>`, i premi
lontani si scontano. In questo caso lo sconto deve entrare anche nel premietto,
altrimenti dondolare torna a convenire. Si prende la quota della stanza in cui
il robot arriva, scontata di un passo, e da questa si sottrae, intera, la quota
della stanza da cui viene. Ad esempio, se un premio ricevuto un passo più in là
vale nove decimi, andare dalla quota $3$ alla $5$ dà
$0{,}9 \times 5 - 3 = 1{,}5$ invece di $2$, e tornare indietro dà
$0{,}9 \times 3 - 5 = -2{,}3$: dopo il giro completo il robot si ritrova sotto
zero.

Su un percorso lungo le quote si cancellano ancora a due a due, anche con lo
sconto: la quota che il robot riceve entrando in una stanza e quella che perde
uscendone, una volta scontate, valgono lo stesso. Resta soltanto la quota della
stanza da cui il robot è partito, che è la stessa qualunque strada prenda dopo.
Un termine uguale per tutte le strade non ne favorisce nessuna, e la meta del
robot resta quella di prima.

`````

`````{tab} Superiore

Il rischio del reward shaping ingenuo è di cambiare la policy ottima, perché un
termine aggiuntivo mal scelto può rendere conveniente un comportamento che
l'obiettivo originale non premia. Ng, Harada e Russell {cite}`ng1999policy`
hanno dimostrato che esiste una forma di shaping che lascia invariate le policy
ottime, e che è l'unica a garantirlo per ogni MDP: il **potential-based reward
shaping**. Si sceglie una funzione potenziale $\Phi(s)$ sugli stati, e si
aggiunge alla ricompensa il termine

$$
F(s, a, s') = \gamma\, \Phi(s') - \Phi(s) ,
$$

dove $\gamma$ è il fattore di sconto. Il risultato principale è che [la policy
ottima dell'MDP modellato coincide con quella dell'MDP originale, *per
qualunque* $\Phi$]{.pt-matita}, e la garanzia deriva da un argomento
telescopico. Nella somma scontata dei termini $F$ ogni potenziale intermedio
compare una volta con il segno più e una volta con il segno meno, per cui di
una traiettoria di $T$ passi sopravvivono soltanto i due termini di bordo,
$-\Phi(s_0) + \gamma^{T}\Phi(s_T)$. Il secondo termine svanisce nei due casi di
interesse: a orizzonte infinito, con $\gamma<1$ e $\Phi$ limitata, perché
$\gamma^{T}\Phi(s_T)\to 0$; nei compiti episodici, con la convenzione (quella
di Ng, Harada e Russell) che $\Phi(s)=0$ sugli stati terminali. Resta allora il
solo $-\Phi(s_0)$, un contributo che dipende dallo stato di partenza e non dal
percorso, e che è quindi identico per tutte le policy.

Osserviamo che nel caso non scontato ($\gamma=1$, ammesso nei compiti
episodici) l'argomento ha un corollario intuitivo: lungo un ciclo chiuso i
termini aggiunti si compensano, e la loro somma è zero. Con $\gamma<1$ i cicli
non danno più somma nulla, ma l'invarianza resta, perché a garantirla è la
somma telescopica.

L'accelerazione, invece, non è garantita. Con un potenziale informativo, cioè
simile al valore vero degli stati, lo shaping accelera l'apprendimento, perché
rende il segnale più denso; con un potenziale mal scelto può rallentarlo. In
nessuno dei due casi sposta l'obiettivo (si veda
{cite}`sutton2018reinforcement`).

`````

## Reward hacking: la lettera contro l'intento

Il pericolo intravisto con il reward shaping è in realtà molto più generale, e
prende il nome di **reward hacking**, cioè «scassinare la ricompensa» (si dice
anche *specification gaming*, «giocare sulle regole scritte»). L'agente
ottimizza esattamente la ricompensa che gli abbiamo scritto, e per
questo [trova scorciatoie che massimizzano quel numero tradendo del tutto ciò
che intendevamo]{.pt-matita}.

```{figure} ../figures/reward-hacking.svg
:name: fig-reward-hacking
:alt: "Grafico con l'intensità dell'ottimizzazione in ascissa. Due curve partono insieme e salgono: la metrica surrogata, quella che stiamo effettivamente massimizzando, e l'obiettivo vero. Oltre un punto segnato come punto di Goodhart le due divergono: la surrogata continua a salire, mentre l'obiettivo vero comincia a scendere."
:width: 92%

Due curve che si separano: quella che continua a salire è il numero che stiamo
massimizzando, quella che a un certo punto scende è ciò che volevamo. In
pratica si vede soltanto la prima, e chi guarda il numero che ottimizza vede
miglioramenti fino alla fine, anche molto dopo il punto in cui le cose hanno
cominciato a peggiorare.
```

Il punto di divergenza della {numref}`fig-reward-hacking` ha una formulazione
celebre: «quando una misura diventa un obiettivo, cessa di essere una buona
misura». Il principio vale per gli agenti come per le organizzazioni, e per la
stessa ragione: la misura era un buon indicatore *finché nessuno concentrava su
di essa tutto lo sforzo*.

Questa regola prende il nome di legge di Goodhart, dall'economista britannico
Charles Goodhart, che nel 1975 la osservò a proposito della moneta: le banche
centrali usavano certi indicatori per capire come andasse l'economia, e quegli
indicatori smisero di funzionare non appena si cercò di controllarli. La frase
fra virgolette, però, è dell'antropologa Marilyn Strathern, che la scrisse nel
1997 studiando come si valutano le università britanniche
{cite}`strathern1997improving`, e che ha portato la legge fuori
dall'economia.

L'esempio diventato emblematico viene da OpenAI {cite}`clark2016faulty`. In
*CoastRunners*, un gioco di corse in barca, l'agente doveva completare un
percorso il più in fretta possibile, ma la ricompensa era stata legata ai punti
raccolti lungo il tragitto, e non all'arrivo. L'agente scoprì che in una laguna
un gruppo di bonus ricompariva a ciclo continuo, e imparò a girare in tondo là
dentro, andando a sbattere e prendendo fuoco: otteneva in media il 20% di punti
in più dei giocatori umani, senza mai finire la gara. Aveva "vinto" secondo la
lettera della ricompensa, e perso secondo qualunque intento ragionevole.

Il punto di divergenza si può anche misurare in cifre, e la {doc}`sezione su
allineamento e governance </AIResponsabile/allineamento-e-governance>` lo fa
con un esempio giocattolo: un modello che fa da giudice sceglie, fra un numero
crescente di risposte scritte, quella che preferisce. Il giudice valuta due
caratteristiche, il merito e la lunghezza, con un margine di errore casuale.
Man mano che le risposte fra cui scegliere aumentano, crescono il merito e la
lunghezza delle risposte scelte, e con loro il voto del giudice, mentre la loro
qualità vera sale fino a un massimo e poi scende sotto il valore iniziale.

`````{tab} Elementare

La barca che gira in tondo si comporta come gli idraulici pagati in base al
numero di tubi sostituiti: prima o poi qualcuno di loro comincerà a sostituire
tubi che funzionavano benissimo. Il metro con cui misuri il lavoro diventa
l'obiettivo, e l'obiettivo vero (un impianto che funziona) passa in secondo
piano.

Con gli agenti succede lo stesso, ed è più insidioso, perché un ottimizzatore
instancabile cerca *ogni* scorciatoia possibile. Il problema non è che l'agente
disobbedisce, ma che obbedisce troppo bene: segue alla lettera un'istruzione
sbagliata. Scrivere
una ricompensa che dica ciò che vogliamo (e non una sua approssimazione
sfruttabile) è molto più difficile di quanto sembri.

Qualche difesa esiste, ma si vede subito fin dove arriva. Se nel contratto con
l'idraulico scrivi quali tubi non vanno toccati, lui cambierà quelli rimasti.
Puoi pagarlo solo a impianto funzionante e mandare qualcuno a controllare il
lavoro un anno dopo, e allora il metro diventa il giudizio di quella persona:
all'idraulico resta da convincere lei. Riformulando l'incarico in tre modi
diversi, per vedere se il risultato regge, scopri quali formulazioni erano
fragili, ma non come si scrive quella giusta. Chi progetta agenti dispone delle
stesse difese, con lo stesso esito: ogni difesa sposta il bersaglio, e nessuna
risolve il problema una volta per tutte.

`````

`````{tab} Superiore

Il reward hacking è la manifestazione, nel RL, della **legge di Goodhart**.
Ogni ricompensa $r$ è una *proxy* misurabile dell'obiettivo reale, e un agente
che massimizza $\mathbb{E}[\sum_t \gamma^t r_t]$ spinge la proxy fino al punto
in cui essa diverge dall'intento. Quanto più l'ottimizzazione è potente, tanto
più è probabile che la soluzione ottima secondo $r$ cada in una regione in cui
proxy e intento non coincidono più.

Le difese, oggetto di ricerca attiva, comprendono vincoli e penalità esplicite,
l'apprendimento della ricompensa dalle preferenze umane (*reward modeling*,
RLHF) e la verifica della robustezza rispetto a piccole modifiche della
specifica; nessuna di esse è risolutiva.

Il risultato formale più netto è negativo. Skalse e colleghi chiamano *non
hackable* una ricompensa surrogata rispetto a quella vera se non esiste una
coppia di policy su cui il ritorno surrogato sale mentre quello vero scende.
Dimostrano poi che, sull'insieme di tutte le policy stazionarie stocastiche,
due ricompense non banali (che non danno lo stesso ritorno a ogni policy) sono
non hackable l'una rispetto all'altra solo se sono *equivalenti*, cioè se
ordinano le policy nello stesso modo; e che lo stesso vale se ci si limita alle
policy quasi ottime {cite}`skalse2022defining`. Ne segue che, con policy
stocastiche, togliere termini alla ricompensa per semplificarla non basta a
renderla sicura: o se ne preserva esattamente l'ordinamento, o esiste una
coppia di policy su cui migliorare la ricompensa surrogata peggiora quella
vera. Su policy deterministiche, invece, possono esistere semplificazioni non
hackable, a condizioni che gli autori caratterizzano.

La difficoltà di fondo, cioè specificare compiutamente ciò che vogliamo
mediante una funzione scalare, è il problema dell'allineamento. Nel reward
hacking l'ottimizzazione tecnica incontra una questione che non è del tutto
tecnica: se abbiamo chiesto la cosa giusta.

`````

Curiosità e reward hacking sono, in un certo senso, le due facce della stessa
libertà. Se diamo all'agente un margine per esplorare oltre ciò che gli
indichiamo, l'agente scopre strategie che non avevamo immaginato: la soluzione
geniale, ma anche la scorciatoia sleale. Per questo progettare l'esplorazione e
progettare la ricompensa riportano alla stessa decisione, cioè a che cosa
spingiamo l'agente a cercare.

La stessa osservazione vale per l'intero percorso dell'RL profondo: dal DQN in
avanti, ogni metodo ha dato all'agente un margine di libertà in più, e subito
dopo ha dovuto trovare il modo di contenerlo.

Nel {doc}`DQN <dqn>` sono servite la memoria di replay e la copia congelata
della rete, per impedire che le stime dei valori esplodessero. Nel
{doc}`gradiente di policy <policy-gradient>` è servito il clipping di PPO,
perché la policy non cambiasse troppo in un solo passo. Nella {doc}`ricerca
ad albero <mcts-alphago>` è servita la probabilità a priori fornita dalla rete,
che orienta le simulazioni ed evita che la ricerca si disperda su tutte le
mosse alla pari. Nel {doc}`controllo continuo <controllo-continuo>` sono stati
introdotti i due critici e il *target policy smoothing*, perché le stime dei
valori di un attore libero di dosare qualunque forza non venissero gonfiate.
Nel {doc}`RL basato su modello <model-based>` si sono tenuti brevi i rollout,
così che gli errori del modello non si accumulassero. Nell’{doc}`imitazione
<imitazione>` si è richiamato l'esperto a etichettare, perché l'allievo non
finisse nel fosso. Nell’{doc}`offline RL <offline-rl>` si è costruito un
recinto attorno ai dati dell'archivio, per evitare che esplodessero le stime su
ciò che nessuno ha mai provato. Nella {doc}`gerarchia <gerarchia>`, infine, le
opzioni sono state aggiunte alle azioni invece di prenderne il posto, per non
perdere le scorciatoie.

Il reward hacking ripete la stessa vicenda all'ultimo livello, quello
dell'obiettivo, con una differenza: qui il contenimento diventa una domanda su
che cosa vogliamo, invece di un accorgimento tecnico. Questa domanda torna
nella {doc}`sezione su allineamento e governance
</AIResponsabile/allineamento-e-governance>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Quando la ricompensa arriva di rado (l'esempio emblematico è *Montezuma's
  Revenge*, dove il DQN otteneva zero), scegliere a caso non basta. È come
  esplorare una città imboccando quasi sempre la strada che sembra migliore e
  tirando un dado a un incrocio ogni tanto: si finisce per girare per ore nello
  stesso quartiere. Serve una spinta deliberata verso ciò che non si è
  ancora visto.
- Il modo più semplice è il premio alla novità, secondo il principio del
  turista curioso: un piccolo premio ogni volta che metti piede in un posto
  nuovo, che si riduce man mano che quel posto ti diventa familiare. Negli
  spazi enormi, dove ogni schermata è unica e nessun posto si ripete mai, le
  visite non si possono contare, e il loro numero si stima.
- L'idea più elegante è la curiosità: il premio va a ciò che sorprende, e non
  a ciò che è raro, come il bambino che spinge il bicchiere oltre il bordo del
  tavolo finché non ha imparato che cosa succede. L'agente si costruisce una
  previsione di come andranno le cose, e riceve un premio ogni volta che la
  previsione è sbagliata. Il premio si esaurisce da sé, perché quando l'agente
  ha imparato non c'è più sorpresa. Questo vale solo se a sorprenderlo è
  qualcosa che ha a che fare con lui (qualcosa che la sua mano può cambiare, o
  che può cambiare il suo gioco): davanti alla pioggia dietro il vetro, che
  nessuno sa prevedere e che non lo tocca, resterebbe lì per sempre.
- Aggiungere premietti intermedi per guidare l'agente (il reward shaping) può
  aiutare molto, ma se sono dati senza criterio possono cambiargli l'obiettivo
  senza che tu te ne accorga: il robot scopre che gli conviene dondolare
  davanti alla porta raccogliendo premietti, senza mai uscire. Esiste però un
  modo di darli che esclude questo rischio: le *differenze di quota*.
- Il pericolo più grave si chiama reward hacking: l'idraulico pagato in base
  ai tubi sostituiti che comincia a sostituire tubi sani, la barca di
  *CoastRunners* che gira in tondo prendendo fuoco. L'agente obbedisce troppo
  bene, seguendo alla lettera un'istruzione sbagliata, e da qui si arriva al
  problema dell'allineamento.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Con ricompense rade (l'esempio emblematico è *Montezuma's Revenge*, dove il
  DQN otteneva zero) l'esplorazione casuale di $\varepsilon$-greedy fallisce,
  perché la probabilità di compiere per caso $n$ azioni insolite consecutive
  scala come $(\varepsilon/|\mathcal{A}|)^n$. Serve un'esplorazione diretta, e
  non rumore locale.
- I bonus di novità *count-based* premiano gli stati poco visitati
  ($\propto 1/\sqrt{N(s)}$, con un $+1$ che evita il valore infinito); negli
  spazi grandi il conteggio esatto non ha senso, e si usano pseudo-conteggi
  ricavati da una densità.
- La curiosità intrinseca trasforma la *sorpresa* in ricompensa: ICM usa
  l'errore di predizione della dinamica in uno spazio di feature appreso, RND
  l'errore commesso nel predire l'uscita di una rete casuale fissa. RND fu,
  secondo i suoi autori, il primo metodo a superare il punteggio umano medio su
  Montezuma senza dimostrazioni né accesso allo stato dell'emulatore. Non
  risolse però il gioco, e l'articolo stesso precisa che l'agente completa il
  primo livello solo occasionalmente. Il gioco è stato risolto poi da
  Go-Explore, che torna agli stati promettenti (nella versione principale
  ripristinando lo stato dell'emulatore) e solo da lì esplora.
- Il reward shaping rende il segnale più denso, ma solo la forma
  *potential-based* $F=\gamma\Phi(s')-\Phi(s)$ (Ng, Harada, Russell, 1999)
  preserva la policy ottima, grazie a un argomento telescopico valido *per
  qualunque* $\Phi$. L'accelerazione, invece, dipende da quanto $\Phi$ è
  informativo.
- Nel reward hacking l'agente ottimizza la *lettera* della ricompensa e non
  l'intento, come la barca di *CoastRunners*. La legge che porta il nome di
  Goodhart, nella formulazione più citata, si deve in realtà a Marilyn
  Strathern (1997). Da qui si arriva al problema dell’allineamento.
```
`````

Da Montezuma a *CoastRunners*, la ricompensa è sempre stata scritta da un
programma, e si è visto che cosa succede quando è scritta male. Quando
l'allineamento tornerà, con gli assistenti conversazionali della sezione
{doc}`Dopo il pre-addestramento </Transformers/post-training>` e poi, per
intero, in {doc}`Allineamento e governance
</AIResponsabile/allineamento-e-governance>`, a dettare la ricompensa saranno
persone che leggono due risposte e dicono quale preferiscono. Quelle risposte
sono testi, e prima bisogna capire come una macchina legge e produce il
linguaggio: è la domanda del capitolo sul {doc}`Natural Language Processing
</NaturalLanguageProcessing/overview>`.
