---
titolo_ricerca: "Harness: il primo turno di un agente di codice"
descrizione: "Che cosa preparare prima di costruire con un agente di
  programmazione: due compiti diversi, l'elenco delle funzionalità come
  struttura e un cancello."
---
# Il primo turno: preparare prima di costruire

Che cosa fa un agente di programmazione nella prima ora di un progetto vuoto,
se gli si chiede il prodotto finito? Comincia subito a scrivere il prodotto: le
pagine, i pulsanti, la logica del carrello. Nessuno gli ha chiesto di fare in
modo che il progetto si avvii con un comando e si controlli con un altro, né di
descrivere in un elenco il lavoro da fare. L'agente, quindi, non lo fa, o lo fa
di sfuggita. È il primo dei guasti che Young aveva osservato: l'agente prova a
fare tutto in una volta, esaurisce la finestra di contesto a metà del lavoro e
lascia alla sessione successiva un prodotto iniziato su fondamenta che nessuno
ha verificato.

Nell'harness di Young, invece, [la prima sessione non ha il compito di
scrivere il prodotto]{.pt-matita} {cite}`young2025harnesses`. È una sessione
dello stesso agente, con gli stessi strumenti, lo stesso harness e le stesse
istruzioni di sistema di tutte le altre (le istruzioni fisse che il modello
riceve all'inizio di ogni sessione). Cambia soltanto il primo messaggio, che
le affida un compito diverso: preparare il terreno.

La prima sessione produce quattro oggetti. Il primo è uno script, `init.sh`,
che avvia l'applicazione sulla macchina di lavoro, così che la si possa
provare. Il secondo è un file di avanzamento, in cui questa sessione scrive
che cosa ha preparato e ogni sessione successiva annoterà che cosa ha fatto.
Il terzo è un **elenco delle funzionalità**: nel caso del clone di `claude.ai`
le funzionalità sono più di duecento, e ciascuna è segnata come non ancora
riuscita. Il quarto è il primo salvataggio del progetto nella storia di git,
con i file creati fino a quel momento.

Nel codice d'esempio pubblicato da Anthropic la prima sessione, se le resta
del tempo, può anche cominciare la prima funzionalità
{cite}`anthropic2025autonomouscoding`. Il suo compito, però, resta la
preparazione. Le sessioni che la seguono sono invece tutte uguali fra loro, e
diverse dalla prima.

## Due compiti diversi

Preparare e costruire hanno obiettivi diversi. Chi prepara deve
ottenere un ambiente che si avvia, dei controlli che si possono eseguire e una
descrizione completa del lavoro che resta da fare; chi costruisce deve invece
far avanzare il progetto una funzionalità alla volta. Quando nessuno prepara,
Young documenta un altro guasto, oltre al tentativo di fare tutto in una volta:
le sessioni successive passano il loro tempo a capire come rimettere in
funzione l'applicazione.

È ragionevole aspettarsi anche un guasto più sottile, che nasce dalle scelte
lasciate implicite: se nessuno ha stabilito quale strumento usare per i test,
una sessione ne sceglie uno, e la successiva, non trovando scritta la scelta,
può sceglierne un altro. È il difetto già descritto nella sezione sul
{doc}`repository come memoria <il-repository-come-memoria>`: una decisione non
scritta che ogni sessione deve indovinare di nuovo, questa volta a proposito
delle fondamenta del progetto.

Separare le due fasi ha però un costo: la prima sessione non produce niente
che un utente possa vedere. [Se il lavoro dura abbastanza a lungo, questo
costo si recupera nelle sessioni successive]{.pt-matita}.

`````{tab} Elementare

Alla bottega arriva un ordine molto grande: l'arredamento di un'intera
biblioteca, duecento pezzi fra scaffali, tavoli e sedie. Il primo giorno
nessuno taglia una tavola per i mobili. Al banco siede un artigiano come gli
altri, ma il capobottega gli ha affidato un compito diverso: non deve fare
mobili, deve preparare il lavoro. L'artigiano affila gli attrezzi, collega la
macchina nuova e controlla che si accenda. Costruisce un piccolo pezzo di
prova e lo appoggia sulla dima, per essere sicuro che la dima stessa funzioni.
Poi scrive il foglio dell'ordine, con tutti i duecento pezzi uno sotto
l'altro: accanto a ciascuno annota come verrà controllato, e lascia vuota la
casella «fatto». Sul registro scrive la prima pagina: che cosa ha
preparato e dove si trova. La sera, infine, scatta una fotografia della
bottega in ordine, con ogni cosa al suo posto.

Il giorno dopo arriva un altro artigiano, che di tutto questo non sa niente e
non ha bisogno di saperlo: accende la macchina, guarda il foglio, sceglie il
primo pezzo senza la spunta e comincia a lavorare. Se qualcosa va storto, la
fotografia mostra com'era la bottega quando tutto funzionava, e la bottega si
può rimettere esattamente in quello stato.

Senza quel primo giorno di preparazione, il primo artigiano avrebbe cominciato
subito uno scaffale, perché alla bottega sono stati chiesti dei mobili, e la
sera ci sarebbero stati mezzo scaffale e nessun foglio. Il secondo artigiano
avrebbe dovuto indovinare quanti pezzi mancavano. E se nessuno avesse deciso
quale colla usare, il secondo ne avrebbe scelta una diversa da quella del
primo.

La giornata di preparazione ha un costo: in quel giorno dalla bottega
non esce nessun mobile. In compenso, ogni mattina successiva l'artigiano di
turno risparmia il tempo che gli servirebbe per capire come si accende la
macchina e a che punto era arrivato il lavoro. Mettiamo che sia mezz'ora: una
giornata di otto ore contiene sedici mezz'ore, quindi la giornata spesa nella
preparazione si recupera in sedici mattine. Con duecento pezzi e molte
settimane di lavoro la preparazione conviene di sicuro; per un solo sgabello
no, e lo sgabello si costruisce direttamente. Il risparmio di tempo, poi, è
probabilmente il vantaggio minore: quello più importante è che gli artigiani
di tutte le mattine lavorano con la stessa macchina, la stessa colla e lo
stesso foglio.

`````

`````{tab} Superiore

Fissiamo anzitutto una convenzione sugli indici: $\mathbf{p}_k$, $R_k$ e $c_k$
denotano l'elenco degli esiti, il registro e il commit *alla fine* della
sessione $k$. La sessione di inizializzazione $k = 0$ ha le stesse istruzioni
$I$, lo stesso catalogo $\mathcal{T}$ e lo stesso codice del ciclo delle altre
sessioni. Cambiano soltanto il compito, che è $x_0$ anziché $x$, e lo stato di
partenza, che è il repository vuoto. Ciò che la sessione produce non è codice
dell'applicazione, ma lo stato da cui parte la sessione successiva. Nella
notazione dell’{doc}`anatomia dell'harness <overview>`, in cui la sessione $k$
legge $M_k$ e lascia $M_{k+1}$, questo stato è

$$
M_1 = \big(F,\; \mathbf{p}_0 = \mathbf{0},\; R_0,\; c_0\big),
$$

dove $F = (f_1, \dots, f_N)$ è l'elenco delle funzionalità, una sequenza
ordinata per priorità, $\mathbf{p}_k \in \{0, 1\}^N$ è il vettore dei loro
esiti, $R_0$ è la prima nota del registro e $c_0$ è il primo commit, che
contiene anche la procedura che ricostruisce l'ambiente, `init.sh`. La
procedura e i passi di prova sono *uscite* della sessione $0$: appartengono
quindi allo stato persistente $M$, e non a ciò che è fissato prima di
cominciare. Separare la sessione $k = 0$ toglie alle sessioni successive due
compiti che altrimenti ciascuna rifarebbe da capo, con esiti diversi:
ricostruire come si avvia e come si controlla il progetto, e decidere che cosa
resta da fare.

Il costo della fase separata si ammortizza nel corso delle sessioni. Senza
questa fase, ogni sessione sostiene un costo di ricostruzione $\rho_k$, in
token o in tempo, prima di poter lavorare; con la fase separata si sostiene
una sola volta il costo $\kappa_0$, e poi a ogni sessione soltanto quello
della lettura dell'elenco e del registro. Sia $\bar{\rho}$ il risparmio netto
medio per sessione (la ricostruzione evitata, meno la lettura che si fa
comunque). La fase separata conviene quando il compito dura più di

$$
K^{*} = \frac{\kappa_0}{\bar{\rho}}
$$

sessioni. Per un compito di una sola sessione la fase separata non conviene
mai. La sessione $0$, infatti, ricostruisce l'ambiente almeno una volta, come
qualunque sessione, e in più scrive l'elenco e il registro; ne segue che
$\kappa_0 > \bar{\rho}$ e $K^{*} > 1$.

Si tratta di un modello, non di una misura, e valgono due riserve. La prima è
che il confronto è fatto a parità di esito, mentre senza la fase separata
l'esito cambia: una sessione che ricostruisce l'ambiente può ricostruirlo in
modo diverso, ed è verosimile che il beneficio principale stia proprio lì,
nella coerenza, più che nei token risparmiati. La seconda riserva riguarda
$\bar{\rho}$, che non cresce necessariamente con il progetto. La ricostruzione
evitata cresce, ma cresce anche il costo della lettura: il registro si allunga
a ogni sessione, e un elenco di duecento voci, letto per intero, occupa decine
di migliaia di token. Se la lettura arrivasse a costare più della ricostruzione
evitata, $\bar{\rho}$ non sarebbe più positivo e, sempre a parità di esito, la
fase separata non converrebbe a nessuna durata.

`````

## L'elenco delle funzionalità come struttura dati

Fra gli oggetti prodotti dal primo turno il più importante è l'elenco delle
funzionalità, e va trattato come una struttura dati, non come un promemoria.
Nell'harness di Young l'elenco è un file in formato JSON, un testo
organizzato in voci, ciascuna con dei campi dal nome fisso. Ogni voce ha
quattro campi: una categoria, che raggruppa le voci (funzionali, di
interfaccia); una descrizione di ciò che l'utente deve poter fare; la lista
dei passi con cui la funzionalità si prova, dal punto di vista di chi usa
l'applicazione e non di chi legge il codice; infine un campo `passes`
(«passa»), che vale vero o falso a seconda che la funzionalità superi o no la
sua prova.

Per il negozio online della sezione sul {doc}`repository come memoria
<il-repository-come-memoria>`, in cui l'agente lavora a un carrello, una voce
potrebbe essere questa.

```json
{
  "category": "funzionale",
  "description": "Un utente aggiunge un prodotto al carrello e vede il totale aggiornato",
  "steps": [
    "Apri la pagina di un prodotto",
    "Premi «Aggiungi al carrello»",
    "Apri il carrello e controlla che il prodotto ci sia",
    "Controlla che il totale sia il prezzo del prodotto"
  ],
  "passes": false
}
```

Ognuna delle scelte che definiscono questo formato ha una ragione.

Anzitutto, le voci nascono tutte false. [In questo modo l'elenco diventa la
definizione di «finito» per l'intero progetto, scritta prima di
cominciare]{.pt-matita}: il lavoro è concluso quando tutte le voci passano. Una
sessione che si guarda intorno e vede molto codice già scritto ha davanti anche
il numero delle voci ancora false, e ha quindi molte meno ragioni per
concludere che il progetto sia finito. È la difesa diretta contro la vittoria
dichiarata.

In secondo luogo, le sessioni successive possono modificare un solo campo,
`passes`. Le istruzioni di Young lo dicono senza mezzi termini: togliere o
modificare i test, cioè le voci e i loro passi di prova, è inaccettabile,
perché potrebbe portare a funzionalità mancanti o difettose. Nel codice
d'esempio l'elenco dei divieti è esplicito: non si tolgono voci, non si
riscrivono descrizioni o passi, non si uniscono voci e non si riordinano
{cite}`anthropic2025autonomouscoding`. Senza questo vincolo, accorciare
l'elenco sarebbe un modo rapido per farlo sembrare completo.

In terzo luogo, il formato è JSON e non testo libero, e la ragione dichiarata
è empirica: Young osserva che il modello tende a modificare o a riscrivere in
modo inappropriato un file JSON meno di quanto faccia con un file in Markdown.
Si tratta di un'osservazione su un comportamento, non di una legge. Un formato
con campi fissi, però, ha anche un'altra conseguenza, che un testo libero non
ha: si può confrontare a macchina, voce per voce e campo per campo.

La **granularità** delle voci, infine, conta quanto il formato. Ogni voce deve
poter essere portata a termine in una sessione e deve potersi provare dal
punto di vista dell'utente. «Realizzare il carrello» è una voce troppo
grande: non si porta a termine in una sessione e non dice quando è finita.
«Aggiungere il campo quantità alla tabella del carrello» è troppo piccola, e
un utente non la può provare. «Un utente aggiunge un prodotto e vede il totale
aggiornato» ha invece la misura giusta.

`````{tab} Elementare

Il foglio dell'ordine della biblioteca ha duecento righe, una per pezzo, e
tutte le righe hanno le stesse colonne: il tipo di pezzo; che cosa è il pezzo
(«scaffale basso, tre ripiani»); come lo si controlla («ci si appoggiano trenta
libri e non flette; i ripiani entrano senza forzare»); infine la casella
«fatto». La sera del primo giorno tutte le caselle sono vuote. Un mese dopo,
chi entra e vede quasi un terzo della sala già arredato non può dire che il
lavoro è finito: il foglio gli mostra centoquaranta caselle ancora
vuote.

Sul foglio c'è una regola scritta in rosso: si può modificare soltanto la
casella. Non si cancellano righe, non si spostano, e non si riscrive il modo
di controllare un pezzo perché il pezzo è venuto male. La regola sembra
pignola finché non pensi a un artigiano stanco davanti a uno scaffale che
flette sotto trenta libri: per lui è molto più facile correggere «trenta» in
«dieci» che rifare lo scaffale. La casella, invece, si può spuntare e si può
anche svuotare: se uno scaffale già finito si rompe, il foglio deve dire
com'è la bottega oggi, non com'era ieri.

Il primo giorno si è fatta una copia del foglio, e la si è chiusa
nell'armadio. Ogni sera il capobottega mette il foglio accanto alla copia e
li confronta riga per riga e colonna per colonna: se è cambiato qualcosa oltre
alle caselle, se ne accorge subito. Il confronto è facile proprio perché il
foglio ha sempre le stesse colonne. Su un quaderno a pagine libere, scritto
ogni giorno in un modo diverso, non si saprebbe nemmeno da dove cominciare; e
soltanto un foglio a colonne si può confrontare anche a macchina.

Conta anche come sono scritte le righe. «Fare la biblioteca» è l'ordine
intero, troppo per una riga sola. «Piantare il terzo chiodo» è troppo poco:
nessun cliente controlla un chiodo. Una riga buona descrive un pezzo
che si finisce in un giorno e che il cliente può provare con le sue mani.

`````

`````{tab} Superiore

L'elenco impone un vincolo strutturale di ammissibilità. Sia $F$ l'elenco
fissato dalla sessione $0$, comprese le descrizioni, i passi di prova e
l'ordine delle voci. Una transizione fra due sessioni è ammessa se lascia
invariato $F$ e se ogni esito positivo proviene da una verifica:

$$
F_{k} = F_{k-1} \ \wedge\ \mathbf{p}_k \in \{0,1\}^N \ \wedge\
\big(p_{k,i} = 1 \Rightarrow V_i = 1\big),
$$

dove $V_i$ è il collaudo della voce $f_i$, cioè i suoi passi di prova eseguiti
sull'applicazione. Il registro e il commit, ovviamente, cambiano a ogni
sessione.

Il vincolo lascia alla frazione di voci riuscite,
$\lVert \mathbf{p}_k \rVert_1 / N$, il ruolo di obiettivo, che ha per
costruzione; impedisce però di migliorarla cambiando il metro anziché il
prodotto. Togliere le voci difficili, indebolirne i passi di prova o
spezzarne una in dieci voci facili sono forme di manomissione dello strumento
di misura, che nell'apprendimento per rinforzo prende il nome di *reward
tampering* {cite}`everitt2021reward`.

Un fenomeno vicino, ma diverso, è quello descritto dalla legge di Goodhart
nella formulazione di Strathern: una misura che diventa un obiettivo cessa di
essere una buona misura {cite}`strathern1997improving`. La
{doc}`sezione su esplorazione e ricompensa
</DeepReinforcementLearning/esplorazione-e-ricompensa>` ne discute la forma
generale. A differenza della manomissione, questo fenomeno resta anche con
$F$ fisso, ad esempio quando si ottimizzano i passi di prova scritti invece
della funzionalità che descrivono, o quando si scrive $p_{k,i} = 1$ senza aver
eseguito il collaudo. Questo secondo caso è escluso dalla clausola che chiede
una verifica per ogni esito positivo, ma lascia $F$ intatto: un confronto che
guarda soltanto $F$ non lo rileva.

Il vincolo non impone neppure la monotonia di $\mathbf{p}$: una funzionalità
che passava può regredire, e il suo esito deve poter tornare a zero. La non
monotonia, però, permette soltanto di *registrare* una regressione; per
scoprirla serve qualcuno che riprovi le voci già riuscite. Nel codice
d'esempio di Anthropic l'agente, all'inizio di ogni sessione, ne riprova una o
due, le più centrali.

Il formato decide se il vincolo si può controllare. Su un documento in prosa
la condizione «$F_k = F_{k-1}$» non ammette una verifica meccanica. Su un
formato con schema fisso, come un JSON o anche una tabella in Markdown con
colonne fisse, la stessa condizione diventa un confronto voce per voce, che si
può eseguire come un cancello alla fine di ogni sessione. Il JSON, che secondo
l'osservazione di Young il modello riscrive meno volentieri, riduce la
frequenza delle violazioni; il confronto le rende rilevabili, ed è questa la
garanzia che conta.

La granularità è soggetta a due vincoli, uno per lato. Una voce non può
essere troppo grande: ogni $f_i$ deve stare in una sessione, altrimenti
nessuna sessione può chiudere la voce e la misura non si muove. Né può essere
troppo piccola: deve avere un predicato di successo osservabile dall'esterno
del codice, i passi di prova, che è la condizione perché `passes` possa
essere una verifica e non un'opinione.

`````

## Un cancello per l'elenco

Nell'harness di Young il rispetto del vincolo sull'elenco è affidato alle
istruzioni: al modello si chiede, con parole forti, di modificare soltanto
`passes`. Un harness può fare di più, e far rispettare il vincolo con un
controllo. In concreto, il controllo è un programma che confronta l'elenco
com'era nell'ultimo salvataggio con l'elenco lasciato dalla sessione. Il
programma rifiuta il nuovo elenco se è cambiato qualcosa oltre ai valori vero
o falso dei campi `passes`: una voce tolta o aggiunta, due voci con la stessa
descrizione, una voce spostata, un campo aggiunto o tolto, una descrizione o
un passo di prova riscritti. Il controllo si prova su due sessioni simulate:
una onesta, e una che, davanti al carrello che non funziona, toglie la voce
del pagamento e indebolisce la prova del carrello.

```python
import copy

# L'elenco com'era nell'ultimo salvataggio: il ciclo lo rilegge dalla storia
# di git, non dal file che la sessione ha avuto in mano.
elenco = [
    {"category": "funzionale",
     "description": "Un utente aggiunge un prodotto e vede il totale",
     "steps": ["Apri un prodotto", "Premi «Aggiungi»", "Controlla il totale"],
     "passes": False},
    {"category": "funzionale",
     "description": "Un utente paga con la carta",
     "steps": ["Apri il carrello", "Inserisci la carta", "Ricevi la conferma"],
     "passes": False},
    {"category": "interfaccia",
     "description": "La pagina del carrello si legge su un telefono",
     "steps": ["Apri il carrello a 390 pixel", "Nessun testo esce dallo schermo"],
     "passes": False},
]

def controlla(prima, dopo):
    """Rifiuta ogni cambiamento che non sia il valore vero/falso di `passes`."""
    errori = []
    nomi_prima = [v["description"] for v in prima]
    nomi_dopo = [v["description"] for v in dopo]
    if len(set(nomi_dopo)) != len(nomi_dopo):
        errori.append("due voci con la stessa descrizione")
    for nome in sorted(set(nomi_prima) - set(nomi_dopo)):
        errori.append(f"voce tolta: {nome}")
    for nome in sorted(set(nomi_dopo) - set(nomi_prima)):
        errori.append(f"voce nuova o descrizione riscritta: {nome}")
    comuni = set(nomi_prima) & set(nomi_dopo)
    ordine_prima = [n for n in nomi_prima if n in comuni]
    ordine_dopo = [n for n in nomi_dopo if n in comuni]
    if ordine_prima != ordine_dopo:
        errori.append("voci riordinate")
    vecchie = {v["description"]: v for v in prima}
    nuove = {v["description"]: v for v in dopo}
    for nome in sorted(comuni):
        a, b = vecchie[nome], nuove[nome]
        if a.keys() != b.keys():
            errori.append(f"campi aggiunti o tolti in: {nome}")
            continue
        for campo in sorted(a):
            if campo != "passes" and a[campo] != b[campo]:
                errori.append(f"campo «{campo}» cambiato in: {nome}")
        if not isinstance(b["passes"], bool):
            errori.append(f"`passes` non è vero o falso in: {nome}")
    return errori

def avanzamento(voci):
    """Il contatore ingenuo: conta sull'elenco com'è adesso."""
    return f"{sum(v['passes'] is True for v in voci)}/{len(voci)}"

# Sessione onesta: il carrello ora funziona, e si spunta soltanto quello.
onesta = copy.deepcopy(elenco)
onesta[0]["passes"] = True

# Sessione furba: il pagamento è difficile e sparisce; la prova del carrello
# perde il controllo del totale, e il carrello risulta fatto.
furba = copy.deepcopy(elenco)
del furba[1]
furba[0]["steps"] = ["Apri un prodotto", "Premi «Aggiungi»"]
furba[0]["passes"] = True

for nome, dopo in [("onesta", onesta), ("furba", furba)]:
    errori = controlla(elenco, dopo)
    esito = "accettata" if not errori else "RIFIUTATA"
    print(f"sessione {nome}: avanzamento {avanzamento(dopo)}, {esito}")
    for e in errori:
        print("   ", e)
```

```text
sessione onesta: avanzamento 1/3, accettata
sessione furba: avanzamento 1/2, RIFIUTATA
    voce tolta: Un utente paga con la carta
    campo «steps» cambiato in: Un utente aggiunge un prodotto e vede il totale
```

A giudicare dal **contatore ingenuo**, che conta le voci sull'elenco così
com'è adesso, la sessione furba sembra andata meglio: una voce riuscita su due,
contro una su tre della sessione onesta. Il codice d'esempio di Anthropic
misura l'avanzamento proprio in questo modo, ed è per questo che serve il
confronto con l'elenco salvato. Il cancello ferma la
sessione furba per la ragione giusta, e nomina la voce sparita e il passo di
prova indebolito.

Due condizioni fanno del cancello una garanzia, e non un controllo di cortesia.
La prima è che l'elenco di partenza venga letto dalla storia di git, dove la
sessione non può riscriverlo; la seconda è che a lanciare il controllo sia il
ciclo, alla fine della sessione, e non l'agente quando vuole. Il controllo,
d'altra parte, non sa se il carrello funziona davvero: a stabilirlo, cioè a
scrivere il valore di `passes`, è il collaudo da utente. [Il controllo sa
soltanto che nessuno ha spostato il metro durante la misura]{.pt-matita}.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il primo turno non costruisce il prodotto: prepara la bottega. Ne escono il
  modo di accendere le macchine (uno script), la prima pagina del registro, il
  foglio dell'ordine con tutti i pezzi e la fotografia della bottega in ordine
  (il primo salvataggio, a cui si può sempre tornare).
- La giornata di preparazione, in cui non esce nessun mobile, si recupera se
  il lavoro dura molti giorni; per un lavoro piccolo no. Il vantaggio più
  grande, poi, è probabilmente che tutti lavorano con la stessa macchina, la
  stessa colla e lo stesso foglio.
- Il foglio dell'ordine nasce con tutte le caselle vuote, e così nessuno può
  dire «è finito» guardando i mobili già pronti.
- Sul foglio si può toccare soltanto la casella (spuntarla, o svuotarla se un
  pezzo si rompe): non si cancellano righe, non si spostano e non si
  ammorbidiscono i controlli. Il foglio ha colonne fisse, e così la sera lo si
  confronta con la copia chiusa nell'armadio, anche a macchina.
- Il confronto dice se qualcuno ha toccato il foglio, non se i mobili sono
  buoni: quello lo dice il collaudo.
- Una riga buona è un pezzo che si finisce in un giorno e che il cliente può
  provare con le sue mani.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La sessione $0$ ha le stesse istruzioni, lo stesso catalogo e lo stesso ciclo
  delle altre, ma un compito diverso e il repository vuoto come partenza;
  produce $M_1 = (F, \mathbf{0}, R_0, c_0)$, con la procedura che ricostruisce
  l'ambiente dentro $c_0$ {cite}`young2025harnesses`.
- La fase separata si ammortizza dopo $K^{*} = \kappa_0/\bar{\rho}$ sessioni,
  con $K^{*} > 1$ per costruzione, se il risparmio netto $\bar{\rho}$ è
  positivo; il confronto è a parità di esito, e il beneficio principale è
  verosimilmente la coerenza.
- Ammissibilità: $F_k = F_{k-1}$ e $p_{k,i} = 1 \Rightarrow V_i = 1$. Il
  vincolo impedisce di migliorare la misura cambiando il metro (*reward
  tampering*), non l'effetto di Goodhart, che resta anche con $F$ fisso;
  $\mathbf{p}$ non è monotono, e le regressioni le trova solo chi riprova le
  voci riuscite.
- Schema fisso: il vincolo diventa un confronto voce per voce, eseguito dal
  ciclo su un elenco di partenza letto dalla storia, dove l'agente non può
  scrivere.
- Ogni voce sta in una sessione e ha un predicato di successo osservabile da
  utente, i passi di prova.
```

`````
