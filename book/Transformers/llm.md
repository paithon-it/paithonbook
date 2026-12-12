---
titolo_ricerca: "LLM: i grandi modelli linguistici e come si addestrano"
descrizione: "Dai dati del web alle leggi di scala, dalla generazione parola per
  parola alla cache KV, fino al prompt e all'apprendimento in contesto."
---
# I grandi modelli linguistici

Nel 1951 Claude Shannon pubblicò uno degli esperimenti più semplici della
storia dell'informatica {cite}`shannon1951prediction`. Copriva una riga di un
testo e chiedeva a una persona di indovinare, lettera dopo lettera, come
continuava; poi contava quanti tentativi erano serviti. Senza conoscere il
contesto, indovinare una lettera dell'alfabeto inglese vuol dire scegliere fra
ventisei possibilità, cioè affrontare un'incertezza di poco meno di cinque bit
(il numero di domande a risposta sì o no che servirebbero per individuare la
lettera). Conoscendo il testo che precede, l'incertezza scende a circa uno:
basta una domanda sola, come per il lancio di una moneta. Il contesto elimina
quindi i quattro quinti dell'incertezza, la grandezza che la {doc}`sezione
sulla teoria dell'informazione </Matematica/teoria-informazione>` chiama
entropia.

Settant'anni dopo, GPT-3 {cite}`brown2020language` fa lo stesso gioco,
indovinare come continua un testo, ma su una scala molto diversa. Come termine
di confronto, negli studi sull'acquisizione del linguaggio si stima che un
ragazzo di tredici anni abbia incontrato meno di 100 milioni di parole, quasi
tutte ascoltate {cite}`warstadt2023call`. GPT-3, durante
l'addestramento, ha letto circa 300 miliardi di *token*, le unità in cui viene
suddiviso il testo, che per l'inglese corrispondono a poco più di 200 miliardi
di parole: più di duemila volte tanto.

Della famiglia GPT si è già parlato nella {doc}`sezione sulle famiglie di
modelli <multimodalita>`: sono Transformer *decoder-only*, addestrati a
predire il token successivo. Lì si è visto anche che GPT-3, arrivato a quella
scala, sapeva eseguire un compito nuovo a partire dalla sola descrizione del
compito nel prompt, a volte accompagnata da due o tre esempi già svolti: è la
capacità detta *few-shot*. Fra il gioco di Shannon e GPT-3 c'è una tappa
intermedia, GPT-2 {cite}`radford2019language`, un modello da 1,5 miliardi di
parametri addestrato nel 2019 su pagine web segnalate dagli utenti di Reddit.
Il titolo dell'articolo che lo presenta enuncia già la tesi: *Language Models
are Unsupervised Multitask Learners*, cioè i modelli di linguaggio imparano da
soli a svolgere molti compiti.

Restano da spiegare da dove vengono i dati, perché «più grande» funziona in
modo così prevedibile da meritare il nome di *leggi*, come si sceglie in
pratica il token da scrivere, e quale accorgimento tecnico impedisce che la
generazione diventi troppo costosa.

## Il pretraining su scala web: i dati

Il **pre-addestramento** (*pretraining*) è la prima di due fasi: il modello
impara la lingua e una parte delle conoscenze sul mondo, e solo
dopo, con il post-training, impara a svolgere compiti. Trecento miliardi di
token non si trovano in nessuna enciclopedia, e un testo di queste dimensioni
può venire, per la maggior parte, solo dal web. Il web, però, mescola testo di
qualità, spam, pagine duplicate e testo generato da macchine, per cui [il testo
raccolto va filtrato, deduplicato e pesato fonte per fonte prima
dell'addestramento]{.pt-matita}. Questa preparazione dei dati è una parte
rilevante del lavoro di chi costruisce un grande modello.

`````{tab} Elementare
Una lingua straniera si può imparare con *un solo tipo di esercizio*:
completare frasi. Non servono né la grammatica né un insegnante che corregga
con la penna rossa: bastano miliardi di esercizi di completamento, ottenuti
coprendo a turno ogni parola di frasi vere. Davanti a «Il gatto nero salta sul
___» provi una parola e, se sbagli, scopri quella giusta e ti correggi; poi
passi a coprire la parola successiva. Il voto che conta è l'errore medio per
parola: il totale degli errori, su miliardi di parole, direbbe soltanto che le
parole erano tante.

Dopo abbastanza esercizi, per completare bene le frasi *devi* aver assimilato
l'ortografia, la grammatica, i modi di dire e perfino alcune nozioni sul mondo:
non puoi completare «la capitale della Francia è ___» se non sai che è Parigi.
Gli esercizi, poi, si preparano senza fatica: qualunque testo esistente
è già un esercizio con la soluzione inclusa.

Serve però una biblioteca sterminata e *pulita*. Se la biblioteca è piena di
doppioni, l'allievo impara a memoria invece di imparare la lingua; se è piena
di spazzatura, impara la spazzatura. Per questo, prima di cominciare a
studiare, si scarta moltissimo materiale: pagine duplicate, testo generato da
macchine, contenuti di bassa qualità. Nessuno legge le pagine per decidere che
cosa scartare: lo decide un giudice automatico, al quale sono stati mostrati
due o tre scaffali scelti con cura, e che conserva le pagine simili a quelle
che ha visto.

Anche dopo la pulizia i testi non contano tutti allo stesso modo. Del
materiale raccolto dal web si legge una parte, mentre gli scaffali
migliori si ripassano più volte: in questo modo pesano nello studio più di
quanto farebbe pensare la loro dimensione.
`````

`````{tab} Superiore
La fonte di dati tipica è **Common Crawl**, un'istantanea del web aggiornata
periodicamente e scaricabile liberamente. Il materiale grezzo va però
raffinato, anzitutto con filtri di qualità (per GPT-3, un classificatore
addestrato a distinguere le pagine simili a corpora di riferimento dal resto
del crawl). Segue una deduplicazione approssimata, detta *fuzzy*, perché i
duplicati favoriscono la memorizzazione e falsano la valutazione; infine si
rimuovono i contenuti indesiderati. Il dataset di GPT-3
{cite}`brown2020language` è una miscela pesata a mano, in cui il peso di una
fonte non è proporzionale alla sua dimensione. Il Common Crawl filtrato
fornisce il 60% dei token visti in
addestramento, mentre le fonti ritenute migliori, che sono anche più piccole,
vengono ripassate più volte (WebText2 quasi tre, Wikipedia più di tre) e pesano
rispettivamente il 22% e il 3%. Completano la miscela due corpora di libri,
all’8% ciascuno; la somma delle quote è 101 per effetto degli arrotondamenti.
Il testo è segmentato in sotto-parole con l'algoritmo BPE descritto nella
{doc}`sezione sui tokenizzatori </NaturalLanguageProcessing/tokenizzatori>`
{cite}`sennrich2016neural`.

L'unica supervisione viene dal testo stesso: si minimizza la cross-entropia sul
token successivo,

$$
\mathcal{L}(\theta) = -\sum_{t=1}^{n} \log p_\theta(x_t \mid x_1, \dots, x_{t-1}),
$$

dove $x_t$ è il token in posizione $t$, $p_\theta$ è la distribuzione prodotta
dal Transformer con parametri $\theta$ (una softmax sull'intero vocabolario) e
la somma è estesa agli $n$ token del corpus. Il corpus però è suddiviso in
sequenze indipendenti: il condizionamento non va oltre la finestra di contesto,
e all'inizio di ciascuna sequenza riparte da capo.

La loss per token, cioè la stessa quantità divisa per $n$, si indica con
$\bar{\mathcal{L}} = \mathcal{L}/n$. La distinzione è importante, perché il
calcolo della perplessità richiede la loss media per token: usare al suo posto
la loss totale equivarrebbe a elevare il risultato alla potenza $n$. La
funzione è la stessa `nn.CrossEntropyLoss` dei problemi di classificazione, qui
con decine di migliaia di classi (i token del vocabolario) e ripetuta miliardi
di volte. La sua riduzione predefinita è la media, quindi restituisce
$\bar{\mathcal{L}}$.

Poiché non serve alcuna etichetta assegnata da una persona, si parla di
apprendimento auto-supervisionato. Sui rischi dei corpora raccolti in questo
modo (bias, contenuti tossici, opacità) il dibattito è aperto e acceso
{cite}`bender2021dangers`.
`````

Ricavare dai dati stessi le risposte da indovinare, senza etichette assegnate
da una persona, è il principio dell’**apprendimento auto-supervisionato**, che
non riguarda soltanto il linguaggio. Con lo stesso principio, nel
{doc}`capitolo sulla visione </VisioneArtificiale/overview>`, si impara a
rappresentare le immagini senza etichette. Così si impara anche a riconoscere
il parlato senza trascrizioni ({doc}`rappresentazioni auto-supervisionate
dell'audio </Audio/rappresentazioni-auto-supervisionate>`) e si allineano le
immagini alle loro didascalie ({doc}`allineare due spazi
</VisioneLinguaggio/allineare-due-spazi>`). Il {doc}`capitolo
sull'auto-supervisione </AutoSupervisione/overview>` lo tratta nel dettaglio e
discute perché funzioni su tanti problemi. Nel linguaggio, una delle ragioni è
che a ogni token il modello riceve una correzione, un segnale molto più fitto
di un'etichetta per ogni fotografia o di un «hai vinto» alla fine di una
partita.

## La ricetta a tre ingredienti: le leggi di scala

Perché proprio modelli *grandi*? La risposta viene da una regolarità osservata
sperimentalmente.

Un modello di linguaggio ha un solo compito, indovinare la parola successiva,
e su questo compito la sua prestazione si misura con precisione. Gli si fa
leggere un testo che non ha mai visto e si guarda quanta probabilità aveva
assegnato alle parole che sono poi comparse: se ne aveva assegnata molta, ha
previsto bene; se ne aveva assegnata poca, ha previsto male. Questa grandezza,
trasformata in modo che diminuisca quando il modello migliora, diventa
l'errore, in inglese *loss*. Dall'errore deriva anche la misura usata per
valutare il modello finito, la perplessità.

Fra il 2020 e il 2022 due lavori hanno misurato, con centinaia di
addestramenti, come cambia questo errore quando crescono le risorse impiegate,
e hanno trovato curve così regolari da chiamarle **leggi di scala** (*scaling
laws*).

`````{tab} Elementare
La ricetta di un modello di linguaggio ha tre ingredienti: la dimensione del
modello, la quantità di testo su cui studia e il calcolo, cioè quante ore di
lavoro dei computer si possono impiegare per addestrarlo. La dimensione si
misura in parametri, i numeri interni che l'addestramento modifica di
pochissimo alla volta: «un modello da sette miliardi» ha sette miliardi di
parametri. La scoperta del 2020 {cite}`kaplan2020scaling` è che, se si
aumentano gli ingredienti tutti insieme, l'errore diminuisce in modo
*prevedibile*: non ci sono salti misteriosi ma una curva regolare, come una
ricetta che riesce sempre un po’ meglio quando si raddoppia ogni ingrediente.

Prevedibile vuol dire che si può provare la ricetta in piccolo, misurare di
quanto migliora a ogni raddoppio e sapere in anticipo come riuscirà quella
grande, prima ancora di infornarla. Il miglioramento, però, è lento: ogni
raddoppio del calcolo riduce l'errore di poco più del tre per cento. E la
ricetta perfetta non si raggiunge mai, perché l'errore non scende sotto una
certa soglia: una parte dell'incertezza appartiene alla lingua stessa, e
nessuna quantità di parametri può eliminarla.

La seconda scoperta, del 2022 {cite}`hoffmann2022training`, è che gli
ingredienti vanno bilanciati: è inutile fare una torta con dieci uova e un
cucchiaio di farina. La regola pratica che ne è emersa è di circa 20 token per
ogni parametro del modello: a un modello da sette miliardi di parametri, ad
esempio, servono centoquaranta miliardi di token da leggere. Il conto si fa in
token, le unità in cui il testo viene suddiviso, e non in parole.

Molti modelli dell'epoca erano enormi, ma avevano studiato troppo poco. Lo
dimostra un modello costruito apposta, **Chinchilla**: ha un quarto dei
parametri del modello con cui è stato messo a confronto, **Gopher**, ha letto
quasi cinque volte più testo con le stesse ore di calcolo, e lo supera. Da
allora «più grande» non basta più: conta il rapporto fra la dimensione del
modello e la quantità di dati.

Venti token per parametro, però, è la proporzione che rende minimo il costo
dell'addestramento. Chi deve poi usare il modello moltissimo ne costruisce uno
più piccolo e gli fa leggere molto più testo, perché ogni risposta di un
modello piccolo costa meno.
`````

`````{tab} Superiore
Kaplan e colleghi {cite}`kaplan2020scaling` osservano che la loss di test per
token, cioè la $\bar{\mathcal{L}}$ definita per il pre-addestramento, segue una
legge di potenza in ciascuna delle tre risorse, purché le altre due non
facciano da collo di bottiglia:

$$
\bar{\mathcal{L}}(N) \approx \left(\frac{N_c}{N}\right)^{\alpha_N}, \qquad
\bar{\mathcal{L}}(D) \approx \left(\frac{D_c}{D}\right)^{\alpha_D}, \qquad
\bar{\mathcal{L}}(C_{\min}) \approx
\left(\frac{C_c}{C_{\min}}\right)^{\alpha_C^{\min}},
$$

dove $N$ è il numero di parametri (esclusi quelli degli embedding), $D$ il
numero di token di addestramento, $C_{\min}$ il calcolo ripartito in modo
ottimale fra modello e dati, e $N_c$, $D_c$ e $C_c$ sono costanti di
normalizzazione. Gli esponenti misurati valgono $\alpha_N \approx 0{,}076$,
$\alpha_D \approx 0{,}095$ e $\alpha_C^{\min} \approx 0{,}050$. Gli autori
raccomandano di basare le previsioni su $C_{\min}$: la curva ottenuta
con una dimensione del batch fissata segue un esponente diverso,
$\approx 0{,}057$.

Gli esponenti sono piccoli: raddoppiare il calcolo riduce la loss di circa il
3,4% ($2^{-0{,}050} \approx 0{,}966$). Il guadagno è modesto, ma resta regolare
su molti ordini di grandezza, e questa regolarità permette di *estrapolare*: la
loss di un modello da miliardi di parametri si può stimare addestrando modelli
da milioni di parametri.

Scritte in questa forma, le tre leggi porterebbero la loss a zero su scale
arbitrariamente grandi. In realtà valgono solo nel regime in cui sono state
misurate, e la forma completa usata per estrapolare aggiunge un termine
costante irriducibile, l'entropia del linguaggio stesso, che nessuna quantità
di parametri può annullare. È la forma adottata da Hoffmann e colleghi.

Gli stessi autori {cite}`hoffmann2022training` correggono la conclusione
operativa di Kaplan, che suggeriva di privilegiare $N$. Rifacendo le misure,
trovano che a budget di calcolo $C$ fissato il minimo della loss si ottiene,
all'incirca, con $N_{\mathrm{opt}} \propto C^{0{,}5}$ e
$D_{\mathrm{opt}} \propto C^{0{,}5}$: modello e dati crescono *insieme*, in
proporzione, con un rapporto quasi costante $D/N \approx 20$ token per
parametro. Qui $N$ conta tutti i parametri, embedding compresi, a differenza
di Kaplan: è una delle differenze di misura fra le due leggi
{cite}`pearce2024reconciling`.

La verifica sperimentale è **Chinchilla**, un modello da 70 miliardi di
parametri addestrato su 1.400 miliardi di token che, a parità di calcolo,
supera Gopher (280 miliardi di parametri, circa 300 miliardi di token). Alla
luce dei risultati del 2022, GPT-3 era fortemente sotto-addestrato.

Per applicare la regola si parte dal costo di un addestramento,
$C \approx 6ND$ operazioni in virgola mobile: due per parametro e per token
nel passaggio in avanti, quattro nella retropropagazione. Il conto trascura
l'attenzione, che per un contesto di $t$ token aggiunge una quota relativa di
circa $t/(12\,d_{\text{model}})$, l’1,4% nel caso di GPT-3
{cite}`kaplan2020scaling`. Ponendo $D = 20N$ si ricava
$C \approx 120N^2$, quindi $N_{\text{opt}} \approx \sqrt{C/120}$. In Python
bastano poche righe:

```python
# il conto di Hoffmann e colleghi: C = 6 N D, e all'ottimo D = 20 N
N, D = 175e9, 300e9                    # GPT-3: parametri e token
C = 6 * N * D
N_opt = (C / 120) ** 0.5               # da C = 6 N (20 N) = 120 N^2
print(f"calcolo di GPT-3: {C:.2e} operazioni")
print(f"all'ottimo: {N_opt/1e9:.0f} miliardi di parametri, "
      f"{20 * N_opt/1e9:.0f} miliardi di token")
print(f"token per 175 miliardi di parametri: {20 * N/1e9:.0f} miliardi")
print(f"Llama 3 8B su 15 000 miliardi di token: {15e12/8e9:.0f} per parametro")
```

```text
calcolo di GPT-3: 3.15e+23 operazioni
all'ottimo: 51 miliardi di parametri, 1025 miliardi di token
token per 175 miliardi di parametri: 3500 miliardi
Llama 3 8B su 15 000 miliardi di token: 1875 per parametro
```

Il budget di calcolo di GPT-3, pari a $3{,}15\cdot10^{23}$ operazioni, sarebbe
stato impiegato in modo ottimale con circa 51 miliardi di parametri e poco più
di mille miliardi di token. Tenendo fissi i 175 miliardi di parametri, la
regola richiederebbe 3.500 miliardi di token.

La legge di Kaplan prescriveva invece $N_{\text{opt}} \propto C^{0{,}73}$.
Hoffmann e colleghi attribuivano la differenza al programma del learning rate,
che Kaplan manteneva uguale per tutti i modelli. Porian e colleghi
{cite}`porian2024resolving` hanno poi riprodotto la legge di Kaplan e hanno
individuato altre tre cause della differenza: il calcolo dell'ultimo strato,
che Kaplan non contava, la durata del riscaldamento (*warmup*) e una
regolazione dell'ottimizzatore che dipende dalla scala. Corretti questi tre
punti, i due risultati coincidono, e un decadimento del learning rate calibrato
con cura non si rivela essenziale.

Hoffmann e colleghi adattano ai dati la forma
$\bar{\mathcal{L}}(N,D) = E + A/N^{a} + B/D^{b}$, dove $E \approx 1{,}69$ è il
termine irriducibile, $A$ e $B$ sono due costanti di adattamento, e gli
esponenti valgono $a \approx 0{,}34$ e $b \approx 0{,}28$. Sono i valori
arrotondati pubblicati nell'articolo. Besiroglu e colleghi
{cite}`besiroglu2024chinchilla`,
ricostruendo i punti sperimentali dai grafici, trovano che quei valori non
descrivono bene l'andamento: il loro adattamento dà $E \approx 1{,}82$,
$a \approx 0{,}35$, $b \approx 0{,}37$, da cui seguono
$N_{\text{opt}} \propto C^{0{,}51}$ e un rapporto ottimo vicino a venti token
per parametro. L'esponente vicino a un mezzo resta valido, mentre i valori
arrotondati non lo sono.

Il rapporto 20 minimizza il costo dell'addestramento, non quello dell'uso: chi
prevede che il modello debba rispondere a molte richieste addestra di proposito
un modello più piccolo su molti più token. La famiglia Llama 3 segue questa
strategia anche per i modelli più piccoli {cite}`grattafiori2024llama3`: quello
da 8 miliardi di parametri ha letto circa 15.000 miliardi di token, quasi 1.900
per parametro.
`````

```{figure} ../figures/chinchilla-2022.svg
:name: fig-chinchilla
:alt: "Due barre che ripartiscono lo stesso budget di calcolo in modo diverso. Gopher spende in 280 miliardi di parametri e 300 miliardi di token: molta capacità, poca esperienza. Chinchilla spende in 70 miliardi di parametri e 1.400 miliardi di token: meno capacità, molta più esperienza."
:width: 90%

Lo stesso budget di calcolo, ripartito in due modi. Chinchilla è quattro volte
più piccolo di Gopher e ha letto quasi cinque volte più testo: a parità di
calcolo, il modello migliore è Chinchilla.
```

Il confronto della {numref}`fig-chinchilla` spiega perché [chiedere quanti
parametri ha un modello non basta più a giudicarlo]{.pt-matita}. Il numero di
parametri dice quanta capacità ha il modello, ma non quanta di quella capacità
sia stata riempita: due modelli con lo stesso numero di parametri possono aver
letto quantità di testo diversissime.

Le leggi di scala descrivono come diminuisce la loss di test nel regime in cui
sono state misurate, cioè di quanto si riducono gli errori del modello
nell'indovinare la parola successiva. Non garantiscono che a una certa scala
compaia un'abilità nuova, e se alcune capacità emergano all'improvviso è una
questione ancora controversa.

## Generare: l'arte di scegliere la parola dopo

Un modello addestrato non produce una parola, ma una distribuzione di
probabilità su tutte le parole possibili. Per *scrivere*, però, bisogna
sceglierne una, poi un'altra, poi un'altra ancora, e il criterio con cui la si
sceglie cambia moltissimo il testo che ne risulta.

I due criteri classici sono quelli della {doc}`sezione sulla traduzione con le
reti </NaturalLanguageProcessing/seq2seq-traduzione>`. Il primo sceglie ogni
volta la parola più probabile e prosegue senza tornare indietro: è la
decodifica *greedy*, cioè «ingorda». Il secondo guarda più lontano: invece di
decidere subito, porta avanti in parallelo le $w$ continuazioni più
promettenti, osserva come proseguono e solo alla fine sceglie la migliore
delle $w$. È la *beam search*, o «ricerca a fascio». La quantità $w$ è un
iperparametro della decodifica, come i parametri $k$, $T$ e $p$ dei metodi di
campionamento: la sceglie chi usa il modello, e non si impara durante
l'addestramento.

Nella traduzione questi due criteri funzionano. Nella generazione libera, ad
esempio quando si scrive un racconto o si risponde a una domanda aperta,
falliscono in un modo curioso, documentato da Holtzman e colleghi
{cite}`holtzman2020curious`: il testo che *massimizza* la probabilità è noioso,
ripetitivo, e spesso finisce per girare in tondo («Il gatto nero salta sul
muro. Il gatto nero salta sul muro. Il gatto nero...»).

Gli stessi autori hanno poi esaminato il testo scritto dalle persone. Hanno
preso pagine di prosa umana e hanno chiesto al modello, parola per parola,
quale probabilità assegnasse a ciascuna. Il risultato è che [noi, quando
scriviamo, non scegliamo quasi mai la sequenza più probabile]{.pt-matita}: le
nostre frasi contengono molte scelte di probabilità media e bassa, e sono
queste a renderle vive. Per scrivere come noi il modello deve quindi correre
qualche rischio, cioè **campionare**: estrarre la parola successiva a caso,
secondo le probabilità che le assegna, invece di scegliere sempre la più
probabile. L'estrazione, poi, si può regolare, in modo da renderla più
prudente o più audace.

```{figure} ../figures/generazione-autoregressiva.gif
:name: fig-generazione-autoregressiva
:alt: "Animazione: la frase «Il gatto» viene evidenziata come contesto, sotto compaiono quattro candidati con le rispettive probabilità in barre orizzontali, il più probabile sale a formare la parola successiva, e il ciclo si ripete fino a «Il gatto nero salta sul muro»."
:width: 90%

Il ciclo della generazione: il modello legge tutto il testo scritto fino a quel
momento, assegna una probabilità a ogni parola possibile, ne sceglie una, la
aggiunge in fondo e ricomincia da capo.
```

Nella {numref}`fig-generazione-autoregressiva` la scelta cade ogni volta sul
candidato più probabile: è la decodifica *greedy*, quella che produce le
ripetizioni in cui il testo gira in tondo. La temperatura, il top-k e il top-p
servono a regolare quanto spesso viene scelto il candidato con la barra più
lunga.

`````{tab} Elementare
Scegliere a caso la parola successiva è come tirare un dado truccato, in cui
ogni faccia è una parola e le parole più probabili escono più spesso. Tre
regolazioni stabiliscono come avviene l'estrazione, e rispondono tutte alla
stessa domanda: quanta sorpresa vogliamo nel testo?

La temperatura regola quanto è truccato il dado. Riprendiamo l'esempio «Il
gatto nero salta sul...» con quattro possibili esiti: muro (probabile), tetto,
divano e pigiama (assurdo). A temperatura *bassa* il dado è molto truccato ed
esce «muro» quasi sempre: il testo è affidabile e prevedibile, ma un po’
monotono. A temperatura 1 il dado rispetta le probabilità del modello. A
temperatura *alta* il dado si avvicina a un dado onesto, in cui tutte le facce
escono con la stessa frequenza: ogni tanto esce «pigiama», e il testo diventa
vivace e rischioso, creativo fino allo sproposito.

Il nome viene dalla fisica, e non ha niente a che fare con il caldo: nelle
formule che descrivono un gas compare la stessa grandezza, e aumentarla fa
muovere le particelle in modo più casuale. Nel modello non si scalda niente,
ma la formula è la stessa.

Il top-k e il top-p agiscono in un altro modo. Se si pensa alle parole come
alle carte di un mazzo, entrambi tolgono dal mazzo le carte peggiori prima di
pescare. Con il **top-k** tieni solo le $k$ carte migliori: con $k=2$, nel
nostro esempio, peschi solo fra «muro» e «tetto», e «pigiama» non può uscire.
Il difetto è che $k$ è fisso, mentre le carte buone sono a volte due e a volte
venti.

Il **top-p** è più flessibile: tieni le carte migliori finché la somma delle
loro probabilità non copre una certa quota del totale, ad esempio il 90%. A
volte bastano due carte, a volte ne servono dieci: il mazzo si adatta alla
situazione. È il metodo proposto da Holtzman e colleghi con il nome di
*nucleus sampling*: si pesca solo dal nucleo delle carte buone, e scompare
la coda delle parole strampalate, che una per una valgono poco ma tutte
insieme pesano.

Le tre regolazioni si usano insieme, e in quest'ordine: prima si decide quanto
è truccato il dado, poi si tolgono dal mazzo le carte peggiori, e solo alla
fine si pesca.
`````

`````{tab} Superiore
Per ogni token del vocabolario il modello produce un punteggio grezzo, il
logit $z_i$, che la softmax con temperatura $T$ converte in una probabilità:

$$
p_i = \frac{\exp(z_i / T)}{\sum_{j=1}^{|\mathcal{V}|} \exp(z_j / T)},
$$

dove $|\mathcal{V}|$ è la cardinalità del vocabolario (la lettera calligrafica
distingue l'insieme delle parole possibili dalla matrice $\mathbf{V}$ dei
*value*) e $T > 0$ divide i logit prima della normalizzazione. Per $T \to 0$
la distribuzione si concentra tutta sul massimo, e si torna alla scelta
greedy; per $T \to \infty$ tende alla distribuzione uniforme. Consideriamo,
come esempio numerico completo, quattro parole con logit
$\mathbf{z} = (2{,}0;\; 1{,}0;\; 0{,}0;\; -2{,}0)$:

| parola   | $z_i$  | $T=0{,}5$ | $T=1$   | $T=2$   |
|----------|--------|-----------|---------|---------|
| muro     | $2{,}0$  | $0{,}867$ | $0{,}657$ | $0{,}474$ |
| tetto    | $1{,}0$  | $0{,}117$ | $0{,}242$ | $0{,}287$ |
| divano   | $0{,}0$  | $0{,}016$ | $0{,}089$ | $0{,}174$ |
| pigiama  | $-2{,}0$ | $0{,}000$ | $0{,}012$ | $0{,}064$ |

A $T=0{,}5$ la probabilità di «muro» passa da 0,657 a 0,867 e «pigiama»
praticamente scompare; a $T=2$ la distribuzione si appiattisce e «pigiama»
sale a 0,064, cioè, in questo contesto, in media un'estrazione su sedici.

Il **top-k** limita il campionamento ai $k$ token di probabilità maggiore e ne
rinormalizza le probabilità: con $k=2$ restano muro e tetto, con
$0{,}657/0{,}899 \approx 0{,}731$ e $0{,}242/0{,}899 \approx 0{,}269$. Il
**top-p** (*nucleus sampling* {cite}`holtzman2020curious`) considera invece il
più piccolo insieme di token, detto *nucleo*, la cui probabilità cumulata
raggiunge la soglia $p$:

$$
\mathcal{V}_p = \text{il più piccolo } \mathcal{V}' \subseteq \mathcal{V} \text{ tale che }
\sum_{i \in \mathcal{V}'} p_i \ge p,
$$

dove i token sono ordinati per probabilità decrescente. Con $p=0{,}9$ e $T=1$
la probabilità cumulata vale $0{,}657 \to 0{,}899 \to 0{,}988$; poiché
$0{,}899 < 0{,}9$, serve anche «divano», e il nucleo è {muro, tetto, divano},
con le probabilità rinormalizzate $(0{,}665;\; 0{,}245;\; 0{,}090)$. A
differenza di $k$, la cardinalità del nucleo si adatta alla forma della
distribuzione: pochi candidati quando il modello è sicuro, molti quando è
incerto. Fra le strategie che Holtzman e colleghi confrontano (greedy, beam
search, campionamento puro, con temperatura e top-k), il top-p è quella che
riproduce meglio le statistiche del testo umano nella generazione libera.

Le tre operazioni si compongono: di solito si applica prima la temperatura,
poi i tagli top-k e top-p, e infine si campiona. L'ordine conta, perché il
nucleo dipende da $T$: con $p = 0{,}9$ contiene due parole a $T = 0{,}5$ e tre
a $T = 1$.
`````

```{figure} ../figures/decoding-sampling.svg
:name: fig-decoding-sampling
:alt: "Tre istogrammi della stessa distribuzione sulla parola successiva dopo «Il gatto nero salta sul», a temperatura 0,5, 1 e 2: a temperatura bassa quasi tutta la probabilità va su «muro», a temperatura alta la distribuzione si appiattisce; sul pannello centrale un riquadro tratteggiato racchiude il nucleo del top-p pari a 0,9, che esclude «pigiama»."
:width: 100%

Le stesse probabilità a tre temperature: più la temperatura è bassa, più la
probabilità si concentra su «muro». Il riquadro tratteggiato racchiude le
parole che il taglio top-p conserva.
```

La {numref}`fig-decoding-sampling` mostra a colpo d'occhio la divisione dei
compiti: la temperatura decide quanto la distribuzione è concentrata, il top-p
dove tagliare la coda. In pratica temperatura e top-p si usano insieme
(temperature fra 0,7 e 0,8 e valori di $p$ attorno a 0,9 sono punti di
partenza comuni), e la scelta dipende dal compito: per una risposta fattuale
conviene una temperatura bassa, per una poesia una temperatura più alta.

## La KV cache

A prima vista la generazione sembra molto costosa, perché è autoregressiva,
come nel decoder della {doc}`sezione sulla struttura del
Transformer <architettura>`: il token prodotto rientra come input e il calcolo
ricomincia. A ogni nuovo token il Transformer dovrebbe allora rileggere *tutta*
la sequenza, e rifare da capo sul prefisso le stesse operazioni dell'attenzione
già eseguite al passo precedente. Nessun sistema reale lavora così: tutti
usano la KV cache, che la {doc}`sezione sull'attenzione in pratica
<attenzione-in-pratica>` ha descritto come struttura dati. Il nome ne descrive
esattamente il funzionamento: K e V sono la *key* e il *value*
dell'attenzione, i vettori che ogni posizione offre come chiave e come valore,
e la *cache* è la memoria in cui si conserva il calcolo già fatto.

`````{tab} Elementare
La KV cache è il taccuino del palazzo descritto nella sezione sull'attenzione
in pratica: ce n'è uno per ogni piano e per ogni lettore. Per ogni parola letta
il taccuino conserva l'etichetta con cui la parola si fa trovare e
l'informazione che
consegna. Quando arriva una parola nuova, il modello scrive soltanto le sue due
righe e consulta le vecchie senza rifarle. Il risultato è identico a quello che
si otterrebbe rileggendo tutto, perché nessuna parola può guardare avanti: ciò
che accade a pagina trecento non cambia gli appunti di pagina dodici. [Il
risparmio è enorme: è la differenza fra voltare pagina e rileggere il libro da
capo a ogni pagina]{.pt-matita}.

Lo svantaggio è lo spazio in memoria: il taccuino si allunga a ogni parola, di
mezzo megabyte per un modello da sette miliardi di parametri, e nelle
conversazioni molto lunghe arriva a occupare tanto spazio quanto il modello
stesso.

Anche con il taccuino, però, resta un lavoro che non si può evitare: per ogni
parola scritta il modello usa tutti i suoi parametri, miliardi di numeri, e
deve rileggerli dalla memoria ogni volta. Al confronto consultare il taccuino
costa poco, e resta la parte minore del lavoro finché il testo da considerare
non diventa lunghissimo: oltre qualche decina di migliaia di parole è il
taccuino a costare di più.
`````

`````{tab} Superiore
[La KV cache evita di ricalcolare le chiavi e i valori del
prefisso]{.pt-matita}. Per ogni strato il costo di un passo scende da
$O(t^2 d + t\,d^2)$ a $O(t\,d + d^2)$, e quello dell'intera generazione di $n$
token da $O(n^3 d + n^2 d^2)$ a $O(n^2 d + n\,d^2)$, come si ricava nella
sezione sull'attenzione in pratica. Per il modello intero questi costi si
moltiplicano per il numero $n_{\text{strati}}$ degli strati.

I due termini vanno tenuti distinti, per non concludere che il costo di un
passo sia dovuto soprattutto all'attenzione. Il termine in $t\,d$ è quello
dell'attenzione, ed è ineliminabile: una RNN, con il suo stato di dimensione
fissa, ne è priva, come mostra il {doc}`confronto con i modelli
precedenti <confronti>`. Il termine in $d^2$ è quello delle matrici dense
(proiezioni e feed-forward), e domina finché il contesto è più corto di
qualche decina di migliaia di token.
Consideriamo ad esempio un modello da 7 miliardi di parametri con le dimensioni
di Llama 2 7B ($n_{\text{strati}} = 32$, $d = d_{\text{model}} = 4096$,
feed-forward SwiGLU con $d_{\text{ff}} = 11\,008$, vocabolario di $32\,000$
token). Si contano due operazioni per ogni parametro delle matrici dense e, per
l'attenzione su $t$ token di contesto, $4\,t\,d$ operazioni per strato:

```python
# le forme di un modello da sette miliardi (quelle di Llama 2 7B)
n_strati, d, d_ff, vocab = 32, 4096, 11008, 32000

per_strato = 4 * d * d + 3 * d * d_ff         # proiezioni e FFN SwiGLU
parametri = n_strati * per_strato + 2 * vocab * d   # embedding e uscita
densi = n_strati * per_strato + vocab * d     # l'embedding non fa conti
print(f"parametri: {parametri/1e9:.2f} miliardi")

# per token: 2 operazioni per parametro denso, e 4 t d per strato
# di attenzione (Q K^T e A V) su t token di contesto
flop_densi = 2 * densi
for t in (1024, 4096, 32768, 131072):
    flop_att = 4 * t * d * n_strati
    quota = flop_att / (flop_att + flop_densi)
    print(f"contesto {t:>6}: attenzione {quota:6.1%}")
print(f"pareggio a {flop_densi/(4 * d * n_strati):.0f} token")

# a una richiesta per volta si rileggono tutti i pesi, 2 byte l'uno
print(f"operazioni per byte di pesi letti: {flop_densi/(2 * parametri):.2f}")
```

```text
parametri: 6.74 miliardi
contesto   1024: attenzione   3.9%
contesto   4096: attenzione  14.0%
contesto  32768: attenzione  56.5%
contesto 131072: attenzione  83.9%
pareggio a 25204 token
operazioni per byte di pesi letti: 0.98
```

Con 1.024 token di contesto l'attenzione rappresenta il 4% del calcolo per
token, con 4.096 il 14%. I due termini si equivalgono attorno ai 25.000 token,
e oltre quella soglia il calcolo per token è dovuto soprattutto
all'attenzione: l’84% con 131.072 token.

Quando il modello elabora una richiesta per volta, però, il tempo dipende da un
altro fattore. A ogni token vanno riletti dalla memoria tutti i pesi, due byte
per parametro a 16 bit, e su ciascun parametro si eseguono circa due
operazioni: in tutto, un'operazione per byte letto. È un valore molto
inferiore al ginocchio del {doc}`modello roofline </GPU/gerarchia-memoria>`,
che per una scheda grafica moderna in mezza precisione supera le centocinquanta
operazioni per byte. In questa situazione generare testo è perciò un
lavoro limitato dalla memoria più che dall'aritmetica, come si vedrà anche
nella {doc}`sezione sui modelli a esperti <mixture-of-experts>`: il collo di
bottiglia è leggere i pesi a ogni parola, non confrontare la parola con quelle
precedenti.

Il calcolo della memoria riprende quello della sezione sull'attenzione in
pratica. Con una testa di chiave e valore per ogni testa di query servono
$2\,n_{\text{strati}}\,d_{\text{model}}$ numeri per token, cioè mezzo megabyte a
16 bit per il modello da sette miliardi di parametri. Una finestra di 4.096
token occupa quindi circa 2 GB *per ogni sequenza nel batch*, da sommare ai
circa 14 GB dei pesi. Con meno teste di chiave e valore questo fabbisogno si
riduce: con GQA a otto gruppi scende a un quarto. Da qui la diffusione di
GQA, oggi la scelta più comune, e di varianti come MQA e MLA.

Lo stesso ragionamento spiega un'asimmetria che si nota usando i servizi
commerciali: elaborare il prompt (il *prefill*, che avviene in parallelo) e
generare i token (la *decodifica*, sequenziale e limitata dalla memoria) hanno
costi molto diversi.
`````

## Programmare con le parole: prompt e in-context learning

La scoperta di GPT-3, già incontrata fra le {doc}`famiglie di modelli
<multimodalita>`, è che spesso, per far eseguire un compito, basta descriverlo
nel prompt con due o tre esempi già svolti {cite}`brown2020language`.

```{figure} ../figures/gpt-2-2019.svg
:name: fig-gpt2-multitask
:alt: "Al centro un unico modello linguistico, addestrato soltanto a prevedere la parola successiva. Da esso si diramano più compiti diversi (rispondere a domande, riassumere, tradurre) che il modello esegue senza essere stato addestrato specificamente su nessuno di essi."
:width: 96%

Un solo obiettivo, molti compiti. Nessuno ha insegnato a questo modello a
riassumere o a tradurre: GPT-2 svolge questi compiti soltanto in modo
approssimativo (nel riassunto di articoli di giornale fa di poco meglio di tre
frasi prese a caso), ma ci riesce senza essere stato addestrato su un solo
esempio del compito.
```

L'osservazione della {numref}`fig-gpt2-multitask` precede GPT-3 e ne spiega la
premessa. Secondo gli autori di GPT-2, un corpus abbastanza vasto contiene
esempi impliciti di molti compiti linguistici, e un modello che prevede bene il
testo può imparare a svolgerli. I loro risultati sostengono questa
congettura solo in parte: un F1 di 55 sulle domande di CoQA, un BLEU di 5
nella traduzione dall'inglese al francese, e un riassunto che supera di poco
tre frasi scelte a caso. GPT-3 riprende la congettura con un modello oltre
cento volte più grande e con gli esempi nel prompt.

Che basti il prompt è sorprendente, perché fino ad allora «adattare un modello»
aveva significato addestrarlo: mostrargli degli esempi, misurare quanto
sbaglia e modificare di pochissimo i suoi numeri interni, per giorni. Con il
prompt questo non serve: il compito viene *descritto in italiano* (o in
inglese), e il modello, completando il testo nel modo più probabile, di fatto
lo esegue. [Il prompt è diventato così un'interfaccia di programmazione in
linguaggio naturale]{.pt-matita}.

Questa capacità si chiama **in-context learning**, cioè apprendimento dal
contesto della singola richiesta. Nessuno l'aveva progettata: nessuna loss la
richiede. Migliora con la scala, anche se i suoi meccanismi di base si formano
già in modelli piccolissimi {cite}`olsson2022induction`. Ne sono un
esempio le *teste di induzione*, che ricopiano il seguito di uno schema già
comparso nel contesto.

La «programmazione» in linguaggio naturale è però fragile. L'ordine degli
esempi nel prompt può far oscillare l'accuratezza da valori vicini allo stato
dell'arte fino al livello del caso {cite}`lu2022fantastically`. Il solo formato
della richiesta (separatori, maiuscole, spazi) la sposta fino a 76 punti su un
modello da 13 miliardi di parametri {cite}`sclar2024quantifying`. Le etichette
degli esempi, al contrario, contano meno di quanto ci si aspetterebbe, tanto
che sostituirle a caso cambia poco {cite}`min2022rethinking`. Infine,
un'istruzione che funziona con un modello può fallire con un altro. Non esiste
un manuale di questo linguaggio, perché in realtà non è un linguaggio di
programmazione.

Dentro il modello, infatti, nessuno esegue un ordine: c'è una macchina che,
dato tutto il contesto, calcola quanto è probabile ogni possibile continuazione
e ne sceglie una. Se cambi il contesto, cambiano le probabilità. L'istruzione
è una parte del contesto come tutte le altre, non un comando, e per questo il
confine fra «istruire» il modello e «suggestionarlo» è sottile. Il **prompt
engineering**, la pratica di formulare richieste che funzionano, è utile, ma
resta una raccolta di euristiche su un sistema che finora nessuno sa
programmare con garanzie.

## Misurare un gigante

Come si valuta un modello di queste dimensioni? La misura più naturale viene
dalla grandezza che il modello impara a minimizzare, cioè dalla sua incertezza
sulla parola successiva. Si chiama perplessità (*perplexity*) ed è
l'esponenziale della loss media per token: indica fra quante scelte
equiprobabili il modello si troverebbe, in media, a ogni passo. Con perplessità
1 il modello sa sempre quale parola viene dopo, e più il valore è basso, minore
è l'incertezza. La perplessità è l'errore delle leggi di scala, cioè quello
che il pre-addestramento fa diminuire, scritto in un'altra forma. Resta la
misura più affidabile della qualità di un modello *come modello di linguaggio*.

`````{tab} Elementare
Per capire la perplessità basta pensare a un dado. Se un modello ha
perplessità 20 su un certo testo, a ogni parola si trova, in media, nella
condizione di chi deve indovinare il risultato di un dado con venti facce,
tutte ugualmente probabili. Un modello migliore scende a dieci, uno molto
migliore a cinque, ma nessuno arriverà mai a uno, perché il linguaggio ha
un'imprevedibilità di fondo che non si può eliminare: è quella che Shannon
misurava coprendo una riga di testo e chiedendo a una persona di indovinare
come proseguiva.

Il numero, però, vale soltanto per il testo su cui è stato misurato. Ad
esempio, la perplessità su una raccolta di leggi e quella su un romanzo non
sono confrontabili, perché le leggi sono scritte in modo molto più
prevedibile. Per confrontare due modelli servono quindi lo stesso testo e la
stessa suddivisione in token. Se le suddivisioni sono diverse, l'unica
alternativa è misurare l'incertezza lettera per lettera, una misura che non
dipende da come il testo viene diviso in token.
`````

`````{tab} Superiore
In formula, con la stessa definizione della {doc}`sezione sulla teoria
dell'informazione </Matematica/teoria-informazione>` e di quella {doc}`sui
modelli n-gram </NaturalLanguageProcessing/modelli-ngram>`, la perplessità è
$2^H$, dove $H$ è la cross-entropia media per token espressa in bit. La parola
«bit» è il punto in cui è facile sbagliare: la cross-entropia del
pre-addestramento si scrive con il logaritmo naturale, quindi la loss per token
$\bar{\mathcal{L}}$ è espressa in *nat* e non in bit.

Per passare dai nat ai bit si moltiplica per $\log_2 e = 1{,}4427$, cioè
$H = \bar{\mathcal{L}}/\ln 2$, e la perplessità si scrive allora più
semplicemente come $e^{\bar{\mathcal{L}}}$. Chi invece mette
$\bar{\mathcal{L}}$ direttamente all'esponente di 2 usa un esponente ridotto
di quel fattore, e ottiene la perplessità vera elevata a $\ln 2 = 0{,}693$: se
la perplessità vera è 20, il risultato è 8.

Il valore dipende inoltre dal corpus e da come il testo è stato suddiviso in
token, quindi la perplessità permette di confrontare due modelli solo sullo
stesso testo e con la stessa segmentazione. Con tokenizzatori diversi si
normalizza per i byte invece che per i token, e si usano i *bit per byte*,

$$
\mathrm{BPB} = \frac{\bar{\mathcal{L}}\; n_{\text{token}}}{n_{\text{byte}}\,\ln 2},
$$

dove $n_{\text{token}}$ e $n_{\text{byte}}$ sono il numero di token e il numero
di byte dello stesso testo. Il numeratore è la cross-entropia dell'intero
testo, in nat; dividendola per i byte invece che per i token si ottiene una
misura confrontabile anche fra modelli che suddividono il testo in modo
diverso.
`````

La perplessità, però, non dice quasi nulla di ciò che interessa a chi usa il
modello: se sa rispondere a domande di diritto, o se sa tradurre. Per misurare
queste capacità si usano batterie di test standardizzati, i **benchmark**. Il
più citato è stato a lungo MMLU (*Massive Multitask Language Understanding*)
{cite}`hendrycks2021measuring`, con domande a scelta multipla su cinquantasette
materie, dal diritto alla fisica.

I risultati dei benchmark vanno letti con un sospetto preciso, quello della
**contaminazione** dei dati di test.

```{figure} ../figures/benchmark-llm-come-si-bara.svg
:name: fig-contaminazione
:alt: "Un grande insieme, i dati di addestramento raccolti dal web, e un piccolo insieme, le domande del benchmark. I due si sovrappongono in una zona evidenziata: le domande di test che compaiono anche nel corpus di addestramento. Su quella zona il punteggio misura ciò che il modello ricorda, non ciò che sa fare."
:width: 88%

Il problema è la zona di sovrapposizione. Perché si formi non serve la
malafede di nessuno: basta che il benchmark sia pubblico e che il corpus venga
dal web.
```

Se un modello ha studiato l'intero web, è probabile che abbia già *visto* le
domande del test, e allora il test misura la sua memoria, non la sua
competenza. Come si vede nella {numref}`fig-contaminazione`, [la
contaminazione non nasce da un imbroglio: è una conseguenza quasi inevitabile
del modo in cui si raccolgono i dati]{.pt-matita}. Per questo è difficile da
escludere: per dimostrare che una domanda *non* è nel corpus bisognerebbe
poterlo ispezionare per intero, e chi pubblica un punteggio quasi mai pubblica
anche i dati.

Il rischio è concreto: gli stessi autori di GPT-3 dedicano al problema
un'analisi accurata, e ammettono che, a causa di un errore nella procedura di
pulizia, una parte delle sovrapposizioni fra corpus e benchmark non era stata
rimossa {cite}`brown2020language`. Il problema, del resto, non si esaurisce
con quel caso: ogni benchmark pubblicato sul web diventa, per il modello
successivo, potenziale materiale di studio.

Quando leggi che «il modello X supera il modello Y di due punti», la prima
domanda da porsi è se il confronto sia stato fatto su dati che nessuno
dei due modelli aveva mai visto.

Il manuale di Jurafsky e Martin {cite}`jurafsky2026speech` tratta in modo
sistematico la perplessità, la decodifica e la valutazione dei grandi modelli
linguistici, nel capitolo sui modelli n-gram e nelle parti dedicate ai
grandi modelli.

### Le abilità emergenti, e il dubbio che siano un miraggio

Su alcuni compiti, come l'aritmetica a più cifre o il ragionamento in più
passi, i modelli piccoli ottengono un punteggio pari a zero; superata una certa
scala, la prestazione sale di colpo, senza una crescita graduale. Da qui il
nome di **abilità emergenti** (*emergent abilities*), e l'ipotesi che
ingrandendo un modello si ottengano capacità non previste.

```{figure} ../figures/emergent-abilities.svg
:name: fig-capacita-emergenti
:alt: "Due grafici affiancati che misurano lo stesso modello al crescere della scala. A sinistra, con una metrica discontinua come la risposta esatta sì o no, la curva resta piatta e poi salta di colpo: sembra un'abilità comparsa all'improvviso. A destra, con una metrica continua come la distanza di edit, la stessa crescita appare come un miglioramento graduale e regolare."
:width: 100%

Lo stesso modello, due metriche. Il gradino del grafico di sinistra dipende
dal modo di assegnare il punteggio, non dai dati: quella metrica dà zero a una
risposta quasi giusta finché la risposta non diventa esatta.
```

I due grafici della {numref}`fig-capacita-emergenti` mostrano lo stesso
modello misurato in due modi diversi.

`````{tab} Elementare

Un'obiezione arrivata in seguito ha mostrato che quel salto dipendeva dal modo
di misurare.

Molti di quei compiti sono valutati con il criterio **tutto-o-niente**: la
risposta a $134 \times 27$ conta come giusta solo se tutte le sue cifre
sono giuste. Con una metrica del genere, un modello che passa dallo sbagliare
tre cifre allo sbagliarne una prende zero in entrambi i casi, e prende uno
quando indovina anche l'ultima cifra. Il salto sta nella *pagella*,
non nel modello.

Se la stessa identica prestazione si misura con un metro graduale, come il
numero di cifre corrette o la probabilità assegnata alla risposta giusta, la
curva diventa regolare e prevedibile. [Il miglioramento c'era ed era continuo,
ma la metrica lo nascondeva]{.pt-matita}.

Questa spiegazione vale però per molti casi, non per tutti. Che gran parte di
quelle curve a gradino dipenda dal metro usato è ormai ben argomentato. Che
ingrandire un modello non gli cambi *mai* niente di qualitativo è invece
un'affermazione più forte, e nessuno l'ha dimostrata. Il dibattito, quindi,
resta aperto.

La lezione vale anche fuori dai grandi modelli linguistici: con una metrica
discontinua, un progresso graduale può sembrare un salto improvviso.

`````

`````{tab} Superiore

Le abilità emergenti sono state documentate da Wei e colleghi
{cite}`wei2022emergent`; la critica che le considera un *miraggio* è di
Schaeffer, Miranda e Koyejo {cite}`schaeffer2023emergent`.

L'argomento della critica parte da due ipotesi. Supponiamo che l'errore per
token diminuisca regolarmente con la scala, come prevedono le leggi di scala, e
che gli errori sui singoli token siano indipendenti fra loro. Allora
l'accuratezza su una risposta di $n$ token valutata in modo esatto vale circa
$p_{\text{tok}}^{\,n}$, dove $p_{\text{tok}}$ è la probabilità di prevedere
correttamente un singolo token. Una funzione di questo tipo resta schiacciata
vicino a zero e poi cresce bruscamente. Ne segue che [la discontinuità è
prodotta dalla non linearità della metrica, non dal modello]{.pt-matita}. Se
si sostituisce l'accuratezza esatta con la distanza di edit fra token o, nei
quesiti a scelta multipla, il voto tutto o niente con il punteggio di Brier
(l'errore quadratico sulle probabilità assegnate alle opzioni), in molti casi
l'emergenza scompare.

Il dibattito non è chiuso, e le due affermazioni vanno tenute distinte. Che
gran parte delle curve «a salto» siano artefatti di misura è ormai ben
argomentato. Che con la scala non avvenga *nessun* cambiamento qualitativo è
un'affermazione più forte, e non dimostrata: fenomeni come
l’*in-context learning* restano difficili da ridurre a un miglioramento
puramente continuo.

La conseguenza pratica è però univoca, e riguarda chiunque valuti un modello:
quando si studia un andamento si usano metriche continue, e si diffida di
qualunque grafico in cui una capacità «appare». Davanti a un grafico del
genere, la prima cosa da verificare è come quella capacità sia stata misurata.

`````

## In pratica: campionare con PyTorch

La temperatura, il top-k e il top-p si implementano in una funzione di venti
righe. L'esempio non usa nessun modello scaricato: i punteggi grezzi, cioè i
*logit* che il modello assegna a ogni token del vocabolario prima di
trasformarli in probabilità, sono scritti a mano, in modo che resti in vista
solo il meccanismo. Le operazioni sono quelle della decodifica,
nell'ordine: la temperatura divide i logit, il top-k e il top-p eliminano i
token meno probabili, e infine si campiona.

```python
import torch

def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    """Sceglie il prossimo token dai logits (tensore di forma [V])."""
    if temperature == 0:                       # caso limite: scelta greedy
        return int(torch.argmax(logits))

    logits = logits / temperature              # 1) temperatura

    if top_k is not None:                      # 2) top-k: solo i k migliori
        soglia = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < soglia, float("-inf"))

    if top_p is not None:                      # 3) top-p: il nucleo
        ordinati, indici = torch.sort(logits, descending=True)
        probs_ord = torch.softmax(ordinati, dim=-1)
        cumulate = torch.cumsum(probs_ord, dim=-1)
        # fuori dal nucleo i token oltre la soglia (il migliore resta sempre)
        fuori = (cumulate - probs_ord) >= top_p
        ordinati[fuori] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, indici, ordinati)

    probs = torch.softmax(logits, dim=-1)      # 4) di nuovo una distribuzione
    return int(torch.multinomial(probs, num_samples=1))

# --- l'esempio numerico del testo: muro, tetto, divano, pigiama ---
logits = torch.tensor([2.0, 1.0, 0.0, -2.0])
for T in (0.5, 1.0, 2.0):
    print(f"T={T}:", torch.softmax(logits / T, dim=-1).round(decimals=3))
```

```text
T=0.5: tensor([0.8670, 0.1170, 0.0160, 0.0000])
T=1.0: tensor([0.6570, 0.2420, 0.0890, 0.0120])
T=2.0: tensor([0.4740, 0.2870, 0.1740, 0.0640])
```

Sono gli stessi numeri dell'esempio su muro, tetto, divano e pigiama: a
$T = 0{,}5$ la distribuzione si concentra su «muro», a $T = 2$ si appiattisce.
Per mostrare il ciclo di generazione basta un modello giocattolo al posto di un
vero Transformer: la struttura del ciclo è identica a quella reale.

```python
import torch

torch.manual_seed(0)

vocab = ["il", "gatto", "nero", "salta", "sul", "muro",
         "tetto", "divano", "e", "poi", "dorme", "."]

def modello_giocattolo(sequenza):
    # un vero LLM restituirebbe qui i logits dell'ultima posizione;
    # noi generiamo logits riproducibili a partire dall'ultimo token
    g = torch.Generator().manual_seed(sequenza[-1])
    return torch.randn(len(vocab), generator=g)

sequenza = [vocab.index("il")]
for _ in range(8):
    logits = modello_giocattolo(sequenza)   # in un LLM vero: forward + KV cache
    prossimo = sample_next(logits, temperature=0.8, top_p=0.9)
    sequenza.append(prossimo)

print(" ".join(vocab[i] for i in sequenza))
# testo sgrammaticato, ovviamente: il "modello" è un generatore casuale.
# Ma il ciclo (forward, campiona, appendi, ripeti) è quello vero.
```

Sostituendo `modello_giocattolo` con un Transformer addestrato si ottiene il
ciclo di generazione di un modello linguistico; mancano ancora la KV cache,
l'elaborazione di più richieste insieme e i criteri di arresto.

Il modello che esce dal pre-addestramento è un **completatore** di testo, non un
assistente. Alla domanda «Qual è la capitale della Francia?» può rispondere
«Qual è la capitale della Spagna? Qual è la capitale dell'Italia?», perché nel
web le liste di domande sono frequenti, e proseguire la lista con un'altra
domanda è una continuazione probabile. Per trasformare il completatore in un
interlocutore che risponde, segue le istruzioni e rifiuta le richieste dannose
serve una seconda fase di addestramento, con procedure proprie: è il
post-training, a cui è dedicata una {doc}`sezione tutta sua <post-training>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un grande modello linguistico fa il gioco di Shannon su scala industriale:
  copre a turno ogni parola di frasi vere e prova a indovinarla, miliardi di
  volte, su una biblioteca raccolta dal web e ripulita. Nessuno deve
  correggergli i compiti: la soluzione è già nel testo.
- Più parametri, più testo da leggere e più ore di calcolo danno un modello
  migliore, in modo prevedibile. Il miglioramento però ha un limite: l'errore
  non scende sotto una certa soglia, perché una parte dell'incertezza
  appartiene alla lingua stessa. Gli ingredienti, inoltre, vanno bilanciati:
  se si vuole spendere il meno possibile per addestrare il modello, la regola
  pratica è una ventina di token per ogni parametro. Chi deve poi usare il
  modello moltissimo ne costruisce uno più piccolo e gli fa leggere più testo.
  Per questo «Quanto è grande?» non basta più come domanda.
- Per scrivere, il modello non sceglie sempre la parola più probabile:
  ne uscirebbe un testo noioso, che finisce per ripetere sé stesso. Tira invece
  un dado, e tre regolazioni decidono quanto quel dado è truccato (la
  temperatura) e quante carte restano nel mazzo da cui pescare (il top-k e il
  top-p).
- Il taccuino della KV cache evita di rileggere tutto da capo a ogni parola:
  gli appunti già presi restano in memoria. Si risparmia tempo, ma si
  occupa più spazio: per questo le conversazioni lunghe costano di più.
- Scrivere un prompt è un modo di programmare il modello con le parole,
  potente e fragile insieme. I punteggi dei test vanno letti sapendo che un
  modello che ha studiato tutto il web potrebbe aver già visto le domande.
- Il modello che esce dal pre-addestramento è un completatore di testo, non un
  assistente: per trasformarlo in un assistente serve una seconda fase, il
  post-training.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un LLM fa il gioco di Shannon su scala industriale: l'unica supervisione è la
  cross-entropia sul token successivo, su corpora web filtrati e deduplicati
  (GPT-3: ~300 miliardi di token, 60% da Common Crawl).
- Leggi di scala: la loss diminuisce come una legge di potenza nei parametri,
  nei dati e nel calcolo {cite}`kaplan2020scaling`, dentro il regime misurato e
  sopra un termine irriducibile. Il bilanciamento che minimizza il costo di
  addestramento è di circa 20 token per parametro
  {cite}`hoffmann2022training`, e chi prevede di rispondere a molte richieste
  addestra di proposito un modello più piccolo su più token. Sulle «abilità
  emergenti» il dibattito è aperto, e conviene prudenza.
- Massimizzare la probabilità produce ripetizioni
  {cite}`holtzman2020curious`; per questo si campiona, con la temperatura (che
  scala i logit), il top-k (i $k$ token più probabili) e il top-p (il nucleo
  che copre una probabilità cumulata $p$).
- La KV cache conserva le chiavi e i valori già calcolati: evita i ricalcoli,
  ma occupa una memoria che cresce con il contesto (~0,5 MB per token in un
  modello da 7 miliardi di parametri con una testa di chiave e valore per ogni
  testa di query, un quarto con GQA a otto gruppi), e per questo i contesti
  lunghi costano. Oltre qualche decina di migliaia di token di contesto (circa
  $6\,d_{\text{model}}$), inoltre, il calcolo per token è dovuto soprattutto
  all'attenzione.
- Il prompt è una forma di programmazione in linguaggio naturale, potente e
  fragile insieme. I risultati dei benchmark vanno letti tenendo conto del
  rischio di contaminazione dei dati di test.
- Il pre-addestramento produce un completatore di testo, non un assistente: per
  ottenere un assistente serve il post-training.
```
`````

Prima del post-training, però, c'è un'idea architetturale che diventa
interessante su grande scala: dare a un modello molti parametri senza che ogni
parola debba attraversarli tutti. È l'idea sviluppata nella {doc}`sezione sui
modelli a esperti <mixture-of-experts>`.
