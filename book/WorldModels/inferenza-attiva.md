---
titolo_ricerca: "Inferenza attiva e principio dell'energia libera"
descrizione: "Che cos'è l'inferenza attiva: agire per non essere sorpresi, i due
  modi di ridurre la sorpresa, come sceglie una mossa e che cosa resta di questa
  teoria."
---
# Agire per non essere sorpresi: l'inferenza attiva

I sistemi descritti finora tengono separate due componenti: da una parte un
modello che impara a prevedere come evolve il mondo, dall'altra una strategia
che, servendosi di quel modello, decide che cosa fare. Prima si addestra il
modello della dinamica, poi lo si usa per scegliere la mossa. Questa divisione
dei compiti è quella dei Dreamer, e vale anche per la JEPA quando le si
affianca un pianificatore.

Esiste però un'impostazione in cui questa separazione non c'è, perché
[predire e decidere sono un'operazione sola]{.pt-matita}. È nata nelle
neuroscienze teoriche e si chiama **inferenza attiva** (*active inference*). Il
nome compare già nella {doc}`sezione sul dibattito attorno al
rinforzo </AutoSupervisione/dibattito-rl>`, dove serviva a spiegare perché chi
vuole un caffè guarda prima il calendario: là se ne vedeva soltanto la
conclusione, qui la teoria si costruisce dall'inizio. La trattazione
complessiva si trova in un libro di Thomas Parr, Giovanni Pezzulo e Karl
Friston {cite}`parr2022active`.

La parola «inferenza» ha qui il significato che ha nei modelli latenti: risalire
alla causa nascosta a partire da ciò che si osserva, e non eseguire un modello
già addestrato. L'inferenza attiva non è il modo in cui oggi si costruiscono i
sistemi, e gli autori stessi ne dichiarano i limiti. Risponde però alla domanda
iniziale, a che cosa serve un modello del mondo, da un punto di vista che
Dreamer e la JEPA non hanno: quello di un essere vivente.

## Un pesce deve restare nell'acqua

Il punto di partenza è un'osservazione biologica, quasi banale: per continuare
a esistere, un organismo deve mantenersi in un piccolo sottoinsieme degli stati
possibili. Un pesce, scrivono gli autori, deve stare nell'acqua; una persona
deve mantenere la temperatura corporea e il battito cardiaco entro un
intervallo stretto, «altrimenti morirà, o più precisamente diventerà
qualcos'altro, per esempio un cadavere». Quell'intervallo non è un obiettivo
che qualcuno ha assegnato alla creatura: è ciò che la definisce.

Supponiamo che il modello interno della creatura assegni una probabilità alta
agli stati in cui essa continua a esistere, che per il pesce sono quelli in cui
si trova nell'acqua. Allora «trovarsi fuori dall'acqua» è per il pesce
un'osservazione estremamente improbabile. Che il modello sia costruito così, e
non come una semplice copia del mondo, è il punto su cui si regge la risposta
all'obiezione più immediata contro la teoria, detta della stanza buia.

In senso tecnico, un'osservazione improbabile è anche molto sorprendente. La
sorpresa di un esito è tanto maggiore quanto meno lo si riteneva probabile, e
la {doc}`sezione sulla teoria dell'informazione
</Matematica/teoria-informazione>` la misura in bit. Ad esempio, un esito che
ti aspettavi una volta su due vale un bit di sorpresa, mentre uno che ti
aspettavi una volta su mille ne vale una decina. [Restare vivi e restare poco
sorpresi diventano così la stessa cosa, detta in due linguaggi
diversi]{.pt-matita}.

## Due modi di smettere di essere sorpresi

Da questa equivalenza nasce l'idea che dà il nome alla teoria, e che riguarda i
modi in cui si può ridurre la sorpresa.

`````{tab} Elementare

Prima di entrare in una stanza ti sei fatto un'idea di come la troverai: la
luce accesa, la sedia al suo posto. Apri la porta, ed è buio. Quello che
prevedevi e quello che trovi non coincidono, e per rimetterli d'accordo hai due
modi.

Il primo modo è cambiare idea: «ah, evidentemente qualcuno ha spento la luce».
Nella stanza non hai toccato niente; hai soltanto aggiornato quello che credi.
Questo si chiama **percepire**.

Il secondo modo è cambiare la stanza: allunghi la mano e accendi la luce.
Adesso il mondo assomiglia a quello che ti aspettavi, e la tua idea di partenza
torna a essere giusta. Questo si chiama **agire**.

Le due strade portano allo stesso risultato: eliminano lo scarto fra quello
che ti aspettavi e quello che trovi. Secondo l'inferenza attiva sono anzi
la stessa operazione, svolta in due direzioni: [percepire piega le tue
idee verso il mondo, agire piega il mondo verso le tue idee]{.pt-matita}.

Resta però una difficoltà: davanti al buio non puoi misurare la sorpresa vera,
perché per calcolarla dovresti conoscere già la spiegazione migliore di tutte,
e non la conosci. Quello che puoi misurare è lo sconcerto, cioè quanto il buio
stona con la spiegazione che in quel momento ti sei data.

Diamo alla scena dei numeri, inventati ma coerenti fra loro. La sorpresa vera
vale 3: è quella che resterebbe anche con la spiegazione migliore possibile,
perché una stanza al buio, quando la credevi illuminata, sorprende comunque un
po’. Se pensi «ci sarà un guasto elettrico», che è una spiegazione poco
plausibile (in casa non si è spento nient'altro), lo sconcerto vale 7, cioè 3
di sorpresa vera più 4 di errore tuo. Se invece ti viene in mente che qualcuno
è uscito e ha spento la luce, che è quasi la spiegazione migliore, lo sconcerto
scende a 3,5, cioè 3 più mezzo punto di errore. Qualunque spiegazione tu trovi,
lo sconcerto non scende mai sotto 3.

Nel linguaggio dell'inferenza attiva lo sconcerto si chiama **energia libera**
(*free energy*). Il nome viene dalla fisica statistica, dove una grandezza con
la stessa forma ha lo stesso nome. L'energia libera è sempre almeno pari alla
sorpresa vera, e quanto la supera misura la distanza fra la tua spiegazione e
quella migliore. A differenza della sorpresa vera, però, si può calcolare, e
per questo è lei la quantità che, secondo la teoria, un organismo cerca
di mantenere bassa.

Esiste poi un terzo modo di ridurre lo sconcerto, che è **imparare**. Se le
sorprese si ripetono, non basta più correggere l'idea che ti sei fatto oggi:
conviene cambiare il modello che produce quelle idee. Secondo gli autori
imparare «non è fondamentalmente diverso dal percepire, opera semplicemente su
una scala di tempo più lenta». Non esiste quindi una fase di addestramento
separata dall'uso: c'è un unico processo, sempre in corso, che procede a
velocità diverse: si percepisce e si agisce da un istante all'altro, si impara
più lentamente.

`````

`````{tab} Superiore

La grandezza minimizzata è l’**energia libera variazionale** (*variational free
energy*). Dato un modello generativo $P(o, s)$ che lega le osservazioni $o$ agli
stati nascosti $s$, e data una distribuzione approssimata $Q(s)$ sugli stati, si
definisce

$$
F \;=\; \mathbb{E}_{Q(s)}\big[\ln Q(s) - \ln P(o, s)\big]
\;=\; \underbrace{D_{\mathrm{KL}}\big[Q(s) \,\|\, P(s \mid o)\big]}_{\ge\, 0}
\;-\; \ln P(o).
$$

La seconda forma mostra che cosa rappresenta questa grandezza. Il termine $-\ln
P(o)$ è la sorpresa, cioè il logaritmo dell'evidenza del modello cambiato di
segno. Poiché la divergenza è non negativa, $F$ è un limite superiore della
sorpresa, e lo scarto fra le due quantità misura quanto $Q$ si discosta dalla
distribuzione a posteriori che si otterrebbe con l'inferenza esatta.

La prima forma spiega perché la si usa: per calcolarla bastano $Q$ e il
modello congiunto $P(o, s)$, mentre l'evidenza $P(o)$ richiederebbe di
marginalizzare su tutti gli stati. Minimizzare $F$ rispetto a $Q$ rende il
limite più stretto e coincide con la consueta inferenza approssimata: si tratta
dello stesso limite variazionale che la {doc}`sezione sul salto
probabilistico </ModelliLatenti/il-salto-probabilistico>` ricava con il nome di
ELBO, cambiato di segno. Scrivendo $\ln P(o, s) = \ln P(s) + \ln P(o \mid s)$
se ne ottiene una terza forma,

$$
F \;=\; \underbrace{D_{\mathrm{KL}}\big[Q(s) \,\|\, P(s)\big]}_{\text{complessità}}
\;-\; \underbrace{\mathbb{E}_{Q(s)}\big[\ln P(o \mid s)\big]}_{\text{accuratezza}},
$$

che è la loss di un VAE con priore $P(s)$ e ha la stessa forma (KL meno
log-verosimiglianza attesa) della loss del modello del mondo di Dreamer. Si
noti che $F$ dipende anche da $o$, e che un agente può procurarsi le proprie
osservazioni agendo.

Ne seguono [tre processi distinti, che corrispondono a tre argomenti diversi
rispetto ai quali si minimizza la stessa quantità]{.pt-matita}:

- rispetto a $Q(s)$ si ha la **percezione**, cioè l'aggiornamento delle
  credenze date le osservazioni;
- rispetto alle azioni, da cui dipende quali $o$ arriveranno, si ha
  l’**azione**;
- rispetto ai parametri del modello generativo si ha l’**apprendimento**, che
  secondo gli autori non è fondamentalmente diverso dalla percezione: «opera
  semplicemente su una scala di tempo più lenta».

Per l'azione occorre distinguere due casi. La scelta di un'azione istante per
istante minimizza $F$. La scelta fra politiche, cioè fra sequenze di azioni
estese nel tempo, richiede invece una seconda grandezza, l’**energia libera
attesa** (*expected free energy*) $G(\pi)$. L'aggettivo «attesa» indica che le
osservazioni future non sono ancora disponibili, e vanno quindi messe in conto
secondo le aspettative dell'agente. Gli autori sottolineano che le due
grandezze sono «matematicamente collegate ma con ruoli distinti e
complementari»: $F$ resta la quantità minimizzata nel tempo, mentre $G$ entra
nel modello generativo come priore sulle politiche. In termini approssimativi,
una politica è tanto più probabile a priori quanto più promette osservazioni
vicine a quelle preferite e poco ambigue {cite}`parr2022active`.

Nei modelli a stati discreti su cui lavora il libro di Parr e colleghi, il
modello generativo ha quattro componenti: la verosimiglianza $\mathbf{A} = P(o
\mid s)$, le transizioni $\mathbf{B}$, le preferenze $\mathbf{C}$ sulle
osservazioni (la $C$ di $P(\tilde{o} \mid C)$ nel paragrafo «Come fa a
scegliere una mossa») e il priore $\mathbf{D}$ sullo stato iniziale. Il priore
sulle politiche è $P(\pi) = \mathrm{softmax}\big(-\gamma\,G(\pi)\big)$, dove
$\gamma > 0$ è la precisione sulle politiche.

Il costo computazionale di questa costruzione è evidente: $G$ va calcolata per
ogni politica, e con $n$ azioni possibili a ogni passo e orizzonte $T$ le
politiche sono $n^T$, un numero che cresce in modo esponenziale con
l'orizzonte. È questa una delle ragioni per cui le realizzazioni si limitano a
spazi di stati piccoli, un limite che gli autori stessi dichiarano.

Infine, minimizzare la sorpresa equivale a massimizzare l'evidenza del modello,
perché le due espressioni sono la stessa con il segno cambiato. In questo
linguaggio, quindi, un agente che si comporta bene è un agente che raccoglie
prove a favore di sé stesso.

`````

## L'obiezione che viene subito, e la sua risposta

Se il fine è non essere sorpresi, la strategia ottima sembra ovvia e insieme
assurda: restare immobili in una stanza vuota e buia, dove non succede mai
niente. È l'obiezione che chiunque solleva alla prima lettura, ed è nota come
**problema della stanza buia** (*dark room problem*). Friston, Thornton e Clark
le hanno dedicato un articolo nel 2012 {cite}`friston2012dark`, e la risposta
che vi danno chiarisce bene il meccanismo della teoria.

`````{tab} Elementare

La risposta è che [la sorpresa non si misura rispetto a quello che capita, ma
rispetto a quello che sei]{.pt-matita}.

Il modello che una creatura porta dentro di sé non è una fotocopia del mondo.
Un pesce che avesse in testa soltanto una fotocopia si limiterebbe a descrivere
la corrente, e si lascerebbe portare. Il suo modello contiene anche le
condizioni in cui deve trovarsi per continuare a esistere. Nessuno ha scritto
per il pesce, su un foglio a parte, un premio per l'acqua: il pesce si aspetta
l'acqua, e se la aspetta un po’ più di quanto i fatti gli garantiscano. Da
questo po’ di ottimismo nasce la spinta a nuotare.

Ecco perché, per un pesce, «essere all'asciutto» è la cosa più sorprendente che
possa capitargli, e restare immobile non lo protegge affatto: se resta fermo
fuori dall'acqua, la sorpresa continua a crescere fino alla fine.

La stanza buia, quindi, non funziona come strategia. Chi resta fermo in un
posto dove non si mangia e non si beve finisce dritto negli stati più
sorprendenti che esistano per un corpo. Un organismo che non vuole essere
sorpreso è costretto a muoversi, a cercare e persino a esplorare, perché lo
stato che vuole occupare non è quello in cui si trova adesso.

Gli autori mostrano che questo principio vale ben oltre i riflessi. Restare
alla temperatura giusta, scrivono, vuol dire sudare, e questa è fisiologia; ma
anche comprarsi da bere, che è psicologia, e mettere l'aria condizionata in una
città intera, che è una faccenda collettiva. Soprattutto vuol dire cercare
l'ombra prima di surriscaldarsi, e in questo caso il rimedio arriva *prima* del
danno. Lo stesso bisogno, restare alla temperatura giusta, si soddisfa dunque
sempre più in anticipo, e per anticipare serve un modello di ciò che succederà.

Questa risposta non convince tutti. Se ogni volta che la teoria sembra
sbagliare basta aggiungere alla creatura una voglia in più, scritta nel suo
modello, la teoria rischia di poter spiegare qualunque cosa; e una spiegazione
che va bene per tutto non dice più niente.

`````

`````{tab} Superiore

In termini formali, la risposta dipende da dove si collocano le preferenze.
Accanto al modello non c'è una funzione di ricompensa: [le condizioni preferite
sono i priori del modello generativo stesso]{.pt-matita}, cioè la distribuzione
delle osservazioni che l'agente si aspetta di incontrare in quanto agente di
quel tipo.

Ne segue una proprietà che gli autori sottolineano: il modello generativo non
può limitarsi a imitare la dinamica esterna, perché in tal caso l'agente la
seguirebbe passivamente. Deve specificare anche le regioni dello spazio
degli stati che l'agente deve visitare per continuare a esistere, e ciò
equivale ad assumere implicitamente che le osservazioni preferite siano più
probabili di quanto siano in realtà. Gli autori chiamano questa assunzione
**bias di ottimismo** (*optimism bias*) e la giudicano necessaria, perché
distingue un modello che descrive il mondo da un modello che prescrive un
comportamento.

Su questo punto l'inferenza attiva si separa nettamente dai world model di
Dreamer e della JEPA. In quei sistemi il modello stima la dinamica, cioè in
quale stato $s_{t+1}$ porti l'azione $a_t$ compiuta nello stato $s_t$: Dreamer
ne stima una distribuzione, $p_\theta(s_{t+1} \mid s_t, a_t)$, e con essa la
ricompensa, mentre la JEPA ne dà una predizione sola. A stabilire che cosa sia
desiderabile, però, è il compito, attraverso una ricompensa o un obiettivo
definiti fuori dal modello. Nell'inferenza attiva, invece, la desiderabilità
sta dentro il modello, sotto forma di priori, e non esiste un secondo oggetto
da specificare.

Questa risposta non chiude la discussione. Sun e Firestone {cite}`sun2020dark`
obiettano che, se ogni comportamento che sembra contraddire la teoria si può
ricondurre a essa inserendo nel modello generativo le preferenze opportune, la
teoria rischia di non escludere più nulla. La stessa obiezione ritorna, in
forma più generale, quando si discute che cosa l'inferenza attiva dimostri.

`````

## Come fa a scegliere una mossa

Sapere che un pesce si muove per non trovarsi all'asciutto non dice ancora
*come* scelga di muoversi. Davanti a due mosse possibili, in base a che cosa un
agente di questo tipo stabilisce quale delle due sia migliore? La risposta
tiene conto anche di quanto una mossa insegna, ed è per questa particolarità
che l'inferenza attiva torna altre due volte nel libro: nella
{doc}`sezione sul dibattito attorno al rinforzo
</AutoSupervisione/dibattito-rl>` e in quella {doc}`sull'esplorazione
</DeepReinforcementLearning/esplorazione-e-ricompensa>`.

`````{tab} Elementare

Prima di muoversi, un agente che ragiona così valuta ogni mossa con due misure.
Nessuna delle due riguarda lo sconcerto di adesso: entrambe dicono quanto la
mossa promette per il seguito. Insieme formano una seconda grandezza, parente
stretta dello sconcerto ma con un compito diverso, che si chiama **energia
libera attesa**: attesa, perché le osservazioni di cui parla non sono ancora
arrivate.

La prima misura è quella che ci si aspetterebbe: dice quanto la mossa porta
l'agente verso le condizioni in cui vuole trovarsi. È il valore di **ottenere**.

La seconda misura è meno ovvia, e dice quanto la mossa gli insegnerebbe su ciò
che ancora non sa. È il valore di **sapere**, e non è un premio di
consolazione: una mossa che non porta da nessuna parte, ma toglie un dubbio,
può valere più di una che avvicina alla meta a occhi chiusi.

L'esempio del caffè, proposto dagli autori e già raccontato nella {doc}`sezione
sul dibattito attorno al rinforzo </AutoSupervisione/dibattito-rl>`, mostra le
due misure al lavoro insieme. Chi non sa che giorno è guarda prima il
calendario: il calendario non lo avvicina al caffè, ma gli dice quale dei due
bar è aperto quel giorno. Le due misure pesano dunque una mossa per la strada
che apre, e non per il passo in sé.

Lo stesso conto porta anche a evitare i posti da cui si vede male. Un vicolo e
una piazza possono essere ugualmente vicini al bar, ma dal vicolo non si riesce
nemmeno a capire se la saracinesca sia alzata. Chi si infila nel vicolo, da
qualunque parte si giri, resta con il dubbio che voleva togliersi.

[Le due misure sono le due metà di un voto solo]{.pt-matita}, che l'agente
cerca di rendere il più alto possibile, e si misurano con la stessa unità. Per
questo nessuno deve decidere a parte quanti punti di curiosità valga un passo
verso la meta: la curiosità è dentro il voto fin dall'inizio.

Quanto l'agente esplori dipende però dalla forza delle sue preferenze. Chi
desidera disperatamente un caffè va dritto al bar che conosce, e in lui il
valore di ottenere schiaccia quello di sapere; chi è tranquillo può
concedersi di scoprire un bar nuovo. In un agente artificiale è chi ne
costruisce il modello a decidere quanto sia forte questa voglia.

`````

`````{tab} Superiore

La quantità che ordina le politiche è l’energia libera attesa $G(\pi)$, e il
suo interesse sta interamente nelle diverse forme in cui si può riscrivere.
Una prima scrittura la scompone in rischio e ambiguità:

$$
G(\pi) \;=\;
\underbrace{D_{\mathrm{KL}}\big[\,Q(\tilde{o} \mid \pi) \,\big\|\, P(\tilde{o} \mid C)\,\big]}_{\text{rischio}}
\;+\;
\underbrace{\mathbb{E}_{Q(\tilde{s} \mid \pi)}\big[\,H\big[P(\tilde{o} \mid \tilde{s})\big]\,\big]}_{\text{ambiguità}},
$$

dove $\tilde{o}$ e $\tilde{s}$ sono le osservazioni e gli stati futuri sotto la
politica $\pi$, $C$ raccoglie le preferenze, cioè i priori sulle osservazioni,
e $H$ è l'entropia. Il **rischio** misura quanto le osservazioni che $\pi$
promette si discostano da quelle preferite. L’**ambiguità** misura quanto, in
media, gli stati visitati da $\pi$ lasciano incerta l'osservazione, cioè quanto
male si vede da quegli stati.

La seconda scrittura esprime $-G(\pi)$ come somma di un **valore epistemico**
(il guadagno di informazione atteso) e di un **valore pragmatico** (l'utilità
delle osservazioni che $\pi$ promette). Le due scritture coincidono quando la
predizione congiunta si fattorizza come $Q(\tilde{o}, \tilde{s} \mid \pi) =
Q(\tilde{s} \mid \pi)\, P(\tilde{o} \mid \tilde{s})$, che è la forma che gli
autori adottano come definizione. È questa la scomposizione che la
{doc}`sezione sul dibattito attorno al
rinforzo </AutoSupervisione/dibattito-rl>` ha usato con l'esempio del caffè.

Poiché $G$ si minimizza, i due valori si massimizzano insieme, e [si misurano
nella stessa unità, il nat, quindi non serve un coefficiente esterno che
converta l'uno nell'altro]{.pt-matita}. Il problema del bilanciamento, però, non
scompare: secondo gli autori è il peso relativo dei due termini a stabilire se
il comportamento sia prevalentemente esplorativo o di sfruttamento. Un breve
calcolo mostra da che cosa dipende questo peso.

Scriviamo le preferenze come $P(\tilde{o} \mid C) \propto e^{\beta\,
u(\tilde{o})}$, dove $u$ è un'utilità e $\beta > 0$ la loro precisione. Il
valore pragmatico vale allora $\beta\, \mathbb{E}_{Q(\tilde{o} \mid
\pi)}[u(\tilde{o})]$ più una costante che non dipende da $\pi$, per cui la sua
differenza fra due politiche cresce con $\beta$, mentre il valore epistemico
non ne dipende. Preferenze più nette spingono quindi verso lo sfruttamento. Nei
modelli concreti chi costruisce il modello sceglie $\beta$, come sceglie la
precisione sulle politiche.

Sviluppando la divergenza, il rischio vale $-H[Q(\tilde{o} \mid \pi)] -
\mathbb{E}_{Q(\tilde{o} \mid \pi)}[\ln P(\tilde{o} \mid C)]$, e contiene dunque
anche l'entropia delle osservazioni previste. Annullare l'ambiguità, di
conseguenza, non elimina ogni spinta a informarsi, perché resta quel termine di
entropia; il caso limite in cui si tolgano anche le preferenze è descritto
dagli autori come «tenersi aperte le opzioni». Scompare invece l'altra metà: la
spinta a cercare i posti da cui si vede bene.

`````

## Che cosa resta, anche senza adottarlo

Le idee che seguono restano valide anche per chi non adotta l'intero quadro. La
prima è una risposta alla domanda iniziale, «a che serve un modello del mondo».
Per l'inferenza attiva la risposta non è «a pianificare meglio», ma a
prevedere: senza un modello di ciò che succederà non si può anticipare niente,
e un organismo che non anticipa arriva sempre tardi. Cercare l'ombra prima di
avere caldo, ad esempio, è un atto di previsione, e nient'altro.

La seconda idea è la scomparsa di un componente che altrove sembra
obbligatorio. Negli altri world model ci sono sempre due oggetti da
specificare, il modello e l'obiettivo, di solito una ricompensa; nell'inferenza
attiva ce n'è uno solo, perché ciò che si desidera è scritto nello stesso posto
in cui è scritto ciò che ci si aspetta. Si tratta di una semplificazione
concettuale reale, ed è per questo che il dibattito sul rinforzo ha chiamato in
causa l'inferenza attiva.

La terza idea riguarda la scala dei tempi. Percepire, agire e imparare sono la
stessa operazione svolta a velocità diverse, e non tre programmi distinti che
si alternano. Chi ha letto il {doc}`capitolo sull'auto-supervisione
</AutoSupervisione/overview>` vi riconosce la versione biologica di ciò che
quel capitolo sostiene sui dati: nessuno scrive il bersaglio, perché il
bersaglio è il segnale successivo.

```{admonition} Due energie, e non sono la stessa cosa
:class: warning
Il {doc}`capitolo sui modelli a energia </ModelliEnergia/overview>` chiama
energia un punteggio di compatibilità, che dice quanto una configurazione «sta
bene insieme»: è l'energia del buttafuori che dà i voti e dei paesaggi in cui
si cerca il punto più basso. L’**energia libera** dell'inferenza attiva misura
invece un'altra cosa: quanto ciò che capita si discosta da ciò che ci si
aspettava, e cresce quando il mondo ci smentisce. Le due parole si somigliano
perché vengono dallo stesso ambito, la fisica statistica, e in qualche punto i
due calcoli si toccano; scambiarle, però, porta fuori strada chi legge
«energia libera» pensando al buttafuori.
```

## Che cosa l'inferenza attiva non dimostra

L'inferenza attiva è una teoria e non un risultato, e i suoi limiti vanno
indicati con la stessa precisione delle sue idee.

Anzitutto, non è con l'inferenza attiva che si addestrano i *world model*
descritti finora, né i sistemi del deep reinforcement learning. L'inferenza
attiva nasce come teoria del comportamento biologico, e le sue realizzazioni
sono modelli di laboratorio su compiti piccoli, non i programmi che giocano a
*Minecraft* o generano video. Quei programmi rappresentano ciò che funziona
oggi; l'inferenza attiva offre un modo di ragionare su di essi.

Inoltre, l'inferenza attiva non si propone come rivale degli altri approcci.
Gli autori, che non hanno cercato alcuna polemica, lo dichiarano in apertura
del loro libro: il quadro «non mira a rimpiazzare altri quadri di riferimento,
come la psicologia comportamentale, la teoria delle decisioni e l'apprendimento
per rinforzo», ma spera piuttosto di comprenderli. Diverse idee già incontrate
si riottengono infatti come casi particolari, e la {doc}`sezione
sull'esplorazione </DeepReinforcementLearning/esplorazione-e-ricompensa>` del
deep reinforcement learning ne mostra una.

Una cornice che spiega tutto va maneggiata con cura, e a questo proposito si
confondono spesso due livelli. Il primo è il *principio* dell'energia libera,
che per chi lo propone ha lo statuto di un principio variazionale, come il
principio di minima azione in fisica: afferma che un sistema che persiste si
può descrivere *come se* minimizzasse $F$. [In questa forma nessun esperimento
lo può smentire]{.pt-matita} (in termini tecnici, non è falsificabile), perché
quasi qualunque comportamento si può descrivere così, scegliendo il modello
generativo e i priori, cioè le aspettative di partenza, che lo producono. È la
critica che gli rivolgono più spesso, anche i filosofi della biologia
{cite}`colombo2021first`, ed è la stessa obiezione già mossa alla risposta
sulla stanza buia.

Il secondo livello è quello delle *teorie di processo* che discendono dal
principio, e queste si possono smentire. Ne sono esempi un'ipotesi
precisa sul modo in cui la corteccia confronterebbe previsioni e segnali (la
*codifica predittiva*) e un modello a stati discreti che predice come una
persona sceglie fra due bar.

Anche l'oggetto tecnico centrale della teoria è discusso. L'energia libera
attesa $G(\pi)$, cioè la grandezza che ordina le mosse, non coincide con
l'energia libera variazionale calcolata sulle osservazioni future. Sceglierla
come criterio, insieme alla spinta a informarsi che porta con sé, è un'ipotesi
aggiuntiva e non una conseguenza di $F$ {cite}`millidge2021whence`.

## La stessa formula, sotto un altro nome

L'energia libera attesa è la versione dell'energia libera rivolta al futuro:
non riguarda le osservazioni di adesso, ma quelle che un piano promette. Gli
autori osservano che, togliendo un termine da una delle sue riscritture, si
riottengono schemi già noti. Uno di questi termini è l'ambiguità, cioè quanto
male si vede da un certo posto. Tolta l'ambiguità, scrivono, «lo schema
risultante corrisponde al controllo sensibile al rischio o al controllo KL
nella teoria del controllo» {cite}`parr2022active`.

Il **controllo KL** (*KL control*) è un problema di controllo in cui al costo
si aggiunge una penalità che dipende da quanto il comportamento si allontana da
un comportamento di riferimento. La penalità si calcola con la divergenza di
Kullback-Leibler della {doc}`sezione sulla teoria dell'informazione
</Matematica/teoria-informazione>`, che dice quanto una distribuzione di
probabilità si discosta da un'altra e vale zero quando le due coincidono. Un
obiettivo della stessa forma è già comparso nella {doc}`sezione sul
post-addestramento </Transformers/post-training>`.

`````{tab} Elementare

La {doc}`sezione sul post-addestramento </Transformers/post-training>` racconta
come un modello di linguaggio venga rifinito sulle preferenze delle persone, e
lì compare la regola d'oro appesa in cucina: «insegui pure il voto più alto, ma
non allontanarti troppo dalla ricetta di partenza».
La regola serve perché il giudice che dà i voti è un'imitazione e ha dei punti
ciechi, e un cuoco lasciato libero finirebbe per cucinare per il giudice invece
che per chi mangia.

La somiglianza salta all'occhio: anche lì l'obiettivo è fatto di due pezzi,
«ottieni quello che vuoi» più «resta vicino a com'eri». Ed è più di una
somiglianza, perché la forma dell'obiettivo è la stessa, scritta con
altre lettere. Lo hanno dimostrato nel 2022 tre ricercatori
{cite}`korbak2022rl`, uno dei quali lavora sull'inferenza attiva.

La regola della cucina sembrava una toppa, cioè un accorgimento pratico contro
un problema pratico. Si scopre invece che era la forma giusta fin dall'inizio,
e che il pezzo «resta vicino a com'eri» non è una precauzione ma metà della
definizione del problema. È questo il tipo di vantaggio che una teoria può dare
anche a chi non la adotta.

La forma è la stessa, ma nei due casi i pezzi svolgono compiti diversi. La
ricetta di partenza non è ciò che il cuoco vuole: quello glielo ha scritto il
giudice su un foglio a parte, e la ricetta è soltanto il punto da cui il cuoco
ha cominciato a cucinare. Il pesce non ha nessun foglio: l’acqua a cui
deve restare vicino è già tutto ciò che vuole. In compenso, restando vicino
alla ricetta, il cuoco continua a preparare anche i piatti su cui il giudice
non è mai stato interpellato, e non finisce per servire sempre lo stesso
piatto.

`````

`````{tab} Superiore

Nell'RLHF si massimizza l'obiettivo

$$
J(\theta) \;=\; \mathbb{E}\big[r_\phi(x, y)\big] \;-\; \beta \, D_{\mathrm{KL}}\big[\pi_\theta \,\|\, \pi_{\text{ref}}\big],
$$

cioè la ricompensa stimata meno la divergenza dalla policy di partenza. Nel
controllo KL si minimizza un costo che somma il costo di stato e la
divergenza da una distribuzione di riferimento. La struttura dei due obiettivi
è la stessa, e in tre righe di calcolo la somiglianza diventa un'identità.

Fissato il prompt $x$, poniamo $\tilde{P}(y) = \pi_{\text{ref}}(y \mid
x)\,e^{\,r_\phi(x, y)/\beta}$, sottintendendo la dipendenza da $x$, e $Z(x) =
\sum_y \tilde{P}(y)$. La funzione $\tilde{P}$ non è normalizzata, e $Z(x)$, che
rappresenta l'evidenza non normalizzata dell'evento «questa uscita è ottima»,
in generale non è una probabilità. Per $r_\phi \le 0$ vale però $Z(x) \le 1$, e
ci si può sempre ricondurre a questo caso sottraendo a $r_\phi$ una costante,
operazione che non cambia la policy ottima. Il rapporto $\pi^\star =
\tilde{P}/Z(x)$ è la policy ottima che la {doc}`sezione sul
post-addestramento </Transformers/post-training>` ricava per altra via. Allora

$$
\frac{J(\theta)}{\beta}
\;=\; -\,\mathbb{E}_{\pi_\theta}\big[\ln \pi_\theta - \ln \tilde{P}\big]
\;=\; -\Big(\underbrace{D_{\mathrm{KL}}\big[\pi_\theta \,\|\, \pi^\star\big]}_{\ge\, 0} \;-\; \ln Z(x)\Big)
\;=\; -\,F .
$$

La $F$ con cui si chiude la catena di uguaglianze è, termine per termine,
l'energia libera variazionale: $\pi_\theta$ svolge il ruolo di $Q$, il modello
generativo non normalizzato è $\tilde{P}$, l'osservazione si riduce al singolo
evento «questa uscita è ottima» e $-\ln Z(x)$, quando $r_\phi \le 0$, è la
sorpresa di quell'evento. Massimizzare l'obiettivo dell'RLHF e minimizzare
un'energia libera variazionale sono quindi la stessa operazione. Il risultato
non è una nostra interpretazione: Korbak, Perez e Buckley lo dimostrano nel
2022, ricavando $J(\theta)$ come ELBO sulla log-verosimiglianza di
quell'evento, con $\pi_{\text{ref}}$ nel ruolo di priore {cite}`korbak2022rl`.
Il terzo autore lavora sull'inferenza attiva, e questo spiega da dove provenga
il collegamento.

Restano però due differenze che nessun passaggio algebrico elimina. La prima è
che i due termini KL non sono lo stesso termine. Nel rischio dell'energia
libera attesa la distribuzione di riferimento coincide con la preferenza,
$P(\tilde{o} \mid C)$; nell'RLHF il riferimento è il priore $\pi_{\text{ref}}$
(il modello pre-addestrato, un artefatto della procedura), mentre la preferenza
è scritta a parte, in $r_\phi$. Riferimento e preferenza stanno dunque in
oggetti diversi, e i due schemi non si corrispondono direttamente: si
collegano soltanto attraverso il quadro comune del **controllo come
inferenza** (*control as inference*), che tratta la scelta di una traiettoria
come l'inferenza di una distribuzione a posteriori.

La seconda differenza riguarda ciò che sparisce togliendo l'ambiguità. Non
sparisce l'intero valore dell'informazione: sviluppando la divergenza, il
rischio conserva il termine $-H[Q(\tilde{o} \mid \pi)]$, e in modo simmetrico
$-\beta D_{\mathrm{KL}}[\pi_\theta \| \pi_{\text{ref}}] = \beta H[\pi_\theta] +
\beta \, \mathbb{E}_{\pi_\theta}[\ln \pi_{\text{ref}}]$, cioè un bonus di
entropia sulla policy più un richiamo al priore. A questo termine gli autori
{cite}`korbak2022rl` attribuiscono il fatto che l'RLHF non collassi su un'unica
risposta e conservi la fluidità e la varietà del modello di partenza. Sparisce
l'ambiguità in senso stretto: nessuno dei due schemi ha stati nascosti da
disambiguare, per cui la spinta a cercare i posti da cui si vede bene non ha su
che cosa agire.

`````

Dal confronto si ricava una conclusione che vale anche fuori dall'algebra:
quando un obiettivo pratico si scrive come «ottieni quello che preferisci, ma
non allontanarti dal punto di partenza», [quella seconda metà è sempre
un'ipotesi su dove sia lecito cercare, mai un dettaglio
implementativo]{.pt-matita}, e quasi sempre è lei a decidere che cosa diventerà
il sistema.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L’inferenza attiva sostiene una tesi semplice e forte: percepire e agire sono
  la stessa operazione, svolta in due direzioni. Davanti a uno scarto fra
  quello che ti aspettavi e quello che trovi, puoi cambiare idea (percepire) o
  cambiare il mondo (agire). Anche imparare è la stessa operazione, soltanto
  più lenta.
- L'obiettivo è non essere sorpresi. All'obiezione ovvia («allora stattene
  fermo in una stanza buia») la teoria ha una risposta, anche se discussa: la
  sorpresa si misura rispetto a quello che sei, non rispetto a quello che
  capita. Per un pesce essere all'asciutto è la cosa più sorprendente
  possibile, e restare immobile non lo aiuta affatto.
- Per questo un organismo è costretto a muoversi, e ad anticipare: non basta
  sudare quando fa caldo, conviene cercare l'ombra prima. Anticipare richiede
  un modello di ciò che succederà, cioè un modello del mondo.
- Prima di scegliere una mossa, un agente di questo tipo la valuta con due
  misure: quanto lo porterebbe verso le condizioni che vuole (il valore di
  ottenere) e quanto gli insegnerebbe su ciò che non sa (il valore di sapere).
  Sono le due metà di un voto solo, misurate con la stessa unità, e quanto
  l'agente esplori dipende da quanto sono forti le sue preferenze.
- La differenza rispetto ai sistemi di Dreamer e della JEPA è che là ci sono
  due cose da scrivere, il modello del mondo e il premio (o la meta), mentre
  qui ce n'è una sola, perché ciò che si desidera sta nello stesso posto in cui
  sta ciò che ci si aspetta.
- La regola d'oro della cucina, con cui si rifiniscono i modelli di linguaggio
  («insegui il voto, ma non allontanarti dalla ricetta di partenza»), ha la
  stessa forma della formula dell'energia libera, scritta con altre lettere, e
  non è una toppa: lo hanno dimostrato tre ricercatori nel 2022. I pezzi delle
  due formule, però, non servono allo stesso scopo.
- L'inferenza attiva non è il seguito di Dreamer e della JEPA: è una teoria su
  come funzionano gli esseri viventi, non il modo in cui oggi si costruiscono i
  programmi che giocano o generano video.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L’energia libera variazionale
  $F = D_{\mathrm{KL}}[Q(s)\|P(s\mid o)] - \ln P(o)$ è un limite superiore
  della sorpresa $-\ln P(o)$, e lo scarto fra le due misura quanto
  l'approssimazione $Q$ si discosta dalla vera distribuzione a posteriori.
  Minimizzare la sorpresa equivale a massimizzare l'evidenza del modello.
- La stessa quantità si minimizza rispetto a tre argomenti diversi: rispetto a
  $Q(s)$ si ha la percezione, rispetto alle azioni (che decidono quali $o$
  arriveranno) l'azione, rispetto ai parametri del modello l'apprendimento, che
  gli autori descrivono come percezione «su una scala di tempo più lenta».
- $F$ e l’energia libera attesa $G(\pi)$ sono due oggetti distinti: $F$ è la
  quantità minimizzata nel tempo, mentre $G$ ordina le politiche ed entra nel
  modello come priore su di esse. $G$ si riscrive come rischio più ambiguità,
  e il suo opposto $-G$ come valore epistemico più valore pragmatico. Da qui
  segue che esplorazione e sfruttamento non richiedono un coefficiente di
  conversione (con la fattorizzazione
  $Q(\tilde o, \tilde s \mid \pi) =
  Q(\tilde s \mid \pi) P(\tilde o \mid \tilde s)$,
  che gli autori adottano come definizione); il bilanciamento lo decidono la
  precisione $\beta$ delle preferenze, che moltiplica le differenze di valore
  pragmatico fra le politiche, e la precisione sulle politiche.
- Le preferenze sono priori del modello generativo, non una ricompensa
  esterna. Da qui viene la risposta all'obiezione della stanza buia: gli stati
  non caratteristici (il pesce all'asciutto) sono i più sorprendenti. La
  risposta resta discussa, perché rischia di rendere la teoria non
  falsificabile. Il modello non può limitarsi a imitare la dinamica esterna, ma
  deve prescrivere gli stati da occupare, e gli autori chiamano bias di
  ottimismo questa asimmetria.
- La differenza strutturale rispetto ai world model di Dreamer e della JEPA è
  che là si hanno un modello della dinamica e, a parte, una ricompensa o un
  obiettivo specificati all'esterno, mentre qui c'è un solo oggetto, perché la
  desiderabilità sta nei priori.
- I limiti dichiarati: le realizzazioni sono modelli di laboratorio e non
  sistemi allo stato dell'arte, anche perché $G$ va calcolata su $n^T$
  politiche ($n$ azioni, orizzonte $T$). Gli autori non propongono il quadro
  come rivale dell'apprendimento per rinforzo, ma come una cornice che lo
  comprende. Infine, una teoria che unifica moltissimo va valutata su ciò che
  vieta, modello per modello.
```

`````

Il pesce, il caffè e la stanza buia descrivono un modello del mondo visto
dall'interno di una creatura, che per usarlo non ha bisogno di disegnare niente.
I generatori video stanno all'estremo opposto: sono macchine che disegnano il
mondo fotogramma per fotogramma, e che hanno riaperto la domanda iniziale.
